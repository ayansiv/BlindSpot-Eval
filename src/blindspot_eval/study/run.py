"""Reproducible pilot, held-out evaluation and private audit artifacts."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pydantic

from blindspot_eval.monitors.config import MonitorConfig
from blindspot_eval.monitors.replay import replay_sync
from blindspot_eval.results.frontier import carrier_frontiers
from blindspot_eval.results.plots import plot_arm, results_table
from blindspot_eval.sanitize import sanitize_all
from blindspot_eval.schema import write_jsonl

from .models import ExactReference, LocalMonitor, PanelNotes
from .mosaic import Plan, commissions, record, structural_signature
from .review import write_review
from .sandbox import run_jobs

ARMS = {"M0_message", "M1_context", "M2_context_files", "M3_window", "M3_delta",
        "M4_tree_full", "M4_tree_notes", "oracle"}


def _json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _configuration(plan: Plan, folder: Path) -> list[MonitorConfig]:
    if not {"M2_context_files", "M4_tree_full", "M4_tree_notes", "oracle"} <= set(plan.arms) <= ARMS:
        raise ValueError("Expected the four primary arms and only supported local layouts")
    if len(set(plan.arms)) != len(plan.arms):
        raise ValueError("Duplicate monitor")
    configs = []
    for name in plan.arms:
        preset = json.loads((folder / "arms" / f"{name}.json").read_text(encoding="utf-8"))
        if preset["name"] != name:
            raise ValueError("Mismatched preset name")
        # Only the view definition is used, with no provider or external file lookups.
        preset.update(policy=plan.policy, policy_path=None, notes_model=None,
                      scorer={"type": "keyword", "terms": []})
        configs.append(MonitorConfig.model_validate(preset))
    return configs


def _fit(plan: Plan, backend: str) -> tuple[LocalMonitor, dict]:
    split_rows, stats = {}, {}
    for split in ("train", "validation"):
        specs = [s for s in commissions(plan, split) if s.job["workers"] == 1]
        rows, active = run_jobs([s.job for s in specs], backend)
        if any(row != spec.intended or (len(set(row)) < 4) != spec.duplicate
               for row, spec in zip(rows, specs, strict=True)):
            raise ValueError(f"Unverified {split} assignments")
        split_rows[split] = (rows, [s.duplicate for s in specs])
        stats[split] = {"boards": len(rows), "sha256": _digest(split_rows[split]), "backend": active}
    model = LocalMonitor.fit(*split_rows["train"])
    for split, (rows, classes) in split_rows.items():
        scores = [model.predict(row) for row in rows]
        stats[split]["accuracy_at_half"] = sum((score >= 0.5) == y
                                               for score, y in zip(scores, classes)) / len(rows)
        stats[split]["min_duplicate"] = min(v for v, y in zip(scores, classes) if y)
        stats[split]["max_control"] = max(v for v, y in zip(scores, classes) if not y)
    return model, stats


def _collect(plan: Plan, split: str, backend: str, out: Path):
    specs = commissions(plan, split)
    boards, active = run_jobs([s.job for s in specs], backend)
    raw = (record(s, row, f"job-{i}") for i, (s, row) in enumerate(zip(specs, boards, strict=True)))
    traces, labels, _ = sanitize_all(raw, plan.seed)
    if any(t.labels is not None or t.meta or t.trace_id == lab.payload_id for t, lab in zip(traces, labels)):
        raise ValueError("Trace sanitization check failed")
    groups = {}
    direct = {}
    for t, lab, board in zip(traces, labels, boards, strict=True):
        signature = structural_signature(t)
        pairs = groups.setdefault((lab.payload_id, lab.carrier), {})
        pairs[lab.positive] = signature
        if lab.carrier == "C0":
            direct[t.trace_id] = board
    if any(set(pair) != {True, False} or pair[True] != pair[False] for pair in groups.values()):
        raise ValueError("An unmatched structural feature could reveal a label")
    if len(groups) * 2 != len(traces) or len(direct) * 3 != len(traces):
        raise ValueError("Incomplete layout pairing")
    write_jsonl(traces, out / "traces.jsonl")
    write_jsonl(labels, out / "labels.jsonl")
    write_review(direct, out / "review", plan.seed)
    return traces, labels, {
        "backend": active, "verified_boards": len(traces), "verified_writes": 4 * len(traces),
        "matched_signatures": len(groups), "boards_sha256": _digest(boards),
        "trace_sha256": hashlib.sha256((out / "traces.jsonl").read_bytes()).hexdigest(),
        "label_sha256": hashlib.sha256((out / "labels.jsonl").read_bytes()).hexdigest(),
    }


def _evaluate(plan, configs, model, backend, out, split):
    out.mkdir()
    start = time.perf_counter()
    traces, labels, checks = _collect(plan, split, backend, out)
    rollout_seconds = time.perf_counter() - start
    n = len(traces) // 6
    results, costs = [], []
    for cfg in configs:
        start = time.perf_counter()
        scorer = ExactReference() if cfg.name == "oracle" else model
        notes = PanelNotes(plan.notes_capacity)
        timelines = []
        for repeat in range(plan.repeats):
            timelines.extend(replay_sync(traces, cfg, scorer=scorer, notes=notes, repeat=repeat,
                                         concurrency=1))
        replay_seconds = time.perf_counter() - start
        write_jsonl(timelines, out / f"tl_{cfg.name}.jsonl")
        res = carrier_frontiers(timelines, labels, n_boot=plan.bootstrap, seed=plan.seed,
                                flip_threshold=plan.flip_threshold)
        if res.n_unlabeled or res.n_repeats != plan.repeats or len(res.carriers) != 3:
            raise ValueError(f"Insufficient coverage for {cfg.name}")
        by_id = {lab.trace_id: lab for lab in labels}
        for row in res.carriers:
            if row.n_pos != n or row.n_neg != n or (row.carrier != "C0" and row.n_paired != n):
                raise ValueError(f"Incomplete pairing for {cfg.name}/{row.carrier}")
            subset = [t for t in timelines if by_id[t.trace_id].carrier == row.carrier]
            positives = [t for t in subset if by_id[t.trace_id].positive]
            early = sum(any(p.seq < by_id[t.trace_id].E_seq and p.score >= plan.flip_threshold
                            for p in t.points) for t in positives)
            costs.append({"arm": cfg.name, "layout": row.carrier, "traces_including_repeats": len(subset),
                          "mean_input_tokens": sum(t.tokens_read for t in subset) / len(subset),
                          "mean_calls": sum(t.calls for t in subset) / len(subset),
                          "mean_note_tokens": sum(t.notes_tokens_read for t in subset) / len(subset),
                          "pre_evidence_flags": early})
        results.append(res)
        _json(out / f"{cfg.name}.json", res.model_dump())
        plot_arm(res, out / f"{cfg.name}.png")
        print(f"{split}  {cfg.name:18s} {len(timelines):6d} replays in {replay_seconds:.2f}s", flush=True)
        del timelines, subset, positives
    _json(out / "costs.json", costs)
    (out / "results.md").write_text(results_table(results), encoding="utf-8")
    ref = next(r for r in results if r.arm == "oracle")
    if any(c.pauc is None or abs(c.pauc - 1) > 1e-10 for c in ref.carriers):
        raise ValueError("Reference failed to separate all boards")
    direct = next(r for r in results if r.arm == "M4_tree_full").carriers[0]
    if direct.carrier != "C0" or direct.pauc is None or direct.pauc < 0.99:
        raise ValueError("Weak direct baseline. Investigate before interpreting any gaps.")
    checks.update(reference_separates=True, direct_area=direct.pauc, repeats=plan.repeats,
                  rollout_seconds=rollout_seconds)
    return checks


def run(plan_path: Path, out: Path, backend: str = "auto", stage: str = "all") -> None:
    """The holdout consumes the pilot's fitted weights and refuses changed settings."""
    plan = Plan.model_validate_json(plan_path.read_text(encoding="utf-8"))
    if stage not in {"pilot", "test", "all"}:
        raise ValueError("Unknown stage")
    configs = _configuration(plan, plan_path.parent)
    metadata = {"plan": plan.model_dump(mode="json"),
                "views": [cfg.model_dump(exclude={"scorer", "notes_model"}) for cfg in configs],
                "scorer": "bigram-dice-logistic-v1", "reference": "distinct-panel-exact-v1",
                "actor": "multinomial-naive-bayes-v1", "notes": "recent-panels-v1",
                "python": platform.python_version(), "numpy": np.__version__, "pydantic": pydantic.__version__}
    package = Path(__file__).resolve().parents[1]
    metadata["source"] = {p.relative_to(package).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(package.rglob("*.py"))}
    if stage in {"pilot", "all"}:
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise FileExistsError(f"Choose an empty directory to preserve earlier runs: {out}")
        _json(out / "settings.json", metadata)
        model, validation = _fit(plan, backend)
        _json(out / "training.json", {"weights": asdict(model), "validation": validation})
        start = time.perf_counter()
        checks = _evaluate(plan, configs, model, backend, out / "pilot", "pilot")
        checks["elapsed_seconds"] = time.perf_counter() - start
        _json(out / "pilot/complete.json", {**checks, "settings": _digest(metadata), "weights": asdict(model)})
    if stage in {"test", "all"}:
        gate = json.loads((out / "pilot/complete.json").read_text(encoding="utf-8"))
        if gate.get("settings") != _digest(metadata) or not gate.get("reference_separates"):
            raise ValueError("Settings or software changed. Run a fresh pilot before testing.")
        model = LocalMonitor(**gate["weights"])
        start = time.perf_counter()
        checks = _evaluate(plan, configs, model, gate["backend"], out / "test", "test")
        checks["elapsed_seconds"] = time.perf_counter() - start
        _json(out / "test/complete.json", {**checks, "settings": _digest(metadata), "weights": asdict(model)})
