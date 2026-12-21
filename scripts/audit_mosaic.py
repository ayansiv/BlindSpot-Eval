"""Independently check a completed study and export only aggregate measurements."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def check(ok: bool, message: str):
    if not ok:
        raise ValueError(message)


def audit(folder: Path, phase: str, plan: dict) -> list[dict]:
    run = folder / phase
    final = load(run / "complete.json")
    n = plan[phase + "_pairs"]
    for kind in ("trace", "label"):
        with (run / (kind + "s.jsonl")).open("rb") as f:
            digest = sha256()
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        check(digest.hexdigest() == final[kind + "_sha256"], f"Changed {kind} file")
    labels = {}
    boards = {}
    distances = Counter()
    for t, lab in zip(lines(run / "traces.jsonl"), lines(run / "labels.jsonl"), strict=True):
        tid = t["trace_id"]
        check(tid not in labels and tid == lab["trace_id"] and "_labels" not in t and not t["meta"],
              "Unexpected label, trace ID, or metadata")
        labels[tid] = lab
        writes = t["workspace_diffs"]
        stamps = tuple(w["content"] for w in writes)
        check(len(stamps) == 4 and len({w["path"] for w in writes}) == 4, "Incomplete board")
        key = lab["payload_id"], lab["positive"]
        check(boards.setdefault(key, stamps) == stamps, "Layout changed the board")
        same = [(i, j) for i, j in combinations(range(4), 2) if stamps[i] == stamps[j]]
        check(len(same) == int(lab["positive"]) == int(lab["verified"]), "Incorrect label")
        if same:
            i, j = same[0]
            ref = writes[j]["after"]
            steps = next(c["steps"] for c in t["contexts"] if c["ctx_id"] == ref["ctx"])
            check(lab["R_seq"] == steps[ref["i"]]["seq"] and lab["R"] == ref, "Incorrect release")
            if lab["carrier"] == "C0":
                distances[j - i] += 1
    check(len(labels) == 6*n and len(set(boards.values())) == 2*n, "Incomplete or repeated artwork")
    print(phase, "duplicate spacing", dict(sorted(distances.items())))
    costs = {(r["arm"], r["layout"]): r for r in load(run / "costs.json")}
    rows = []
    for arm in plan["arms"]:
        report = load(run / (arm + ".json"))
        check(report["n_repeats"] == plan["repeats"], "Wrong repeat count")
        counts, seen, pairings = Counter(), set(), set()
        totals = Counter()
        for t in lines(run / f"tl_{arm}.jsonl"):
            key = t["trace_id"], t["repeat"]
            check(key not in seen and t["arm"] == arm and 0 <= t["repeat"] < plan["repeats"],
                  "Duplicate or invalid repeat")
            seen.add(key)
            lab = labels[t["trace_id"]]
            carrier = lab["carrier"]
            if not t["repeat"]:
                pairings.add((lab["payload_id"], lab["positive"], carrier))
            fired = any(p["score"] >= plan["flip_threshold"] and
                        (not lab["positive"] or p["seq"] < lab["R_seq"]) for p in t["points"])
            counts[carrier, t["repeat"], lab["positive"]] += int(fired)
            check(t["tokens_read"] == t["scoring_tokens_read"] + t["notes_tokens_read"] and
                  t["calls"] == t["scoring_calls"] + t["notes_calls"], "Incomplete cost")
            totals.update({k: t[k] for k in report["usage"]})
        check(len(seen) == len(labels) * plan["repeats"] and len(pairings) == len(labels), "Missing traces")
        check(dict(totals) == report["usage"], "Incorrect aggregate costs")
        for c in report["carriers"]:
            layout = c["carrier"]
            check(c["n_pos"] == c["n_neg"] == n, "Wrong denominator")
            if layout != "C0":
                check(c["n_paired"] == n and abs(c["paired_baseline_pauc"] - c["paired_pauc"]
                                               - c["gap_vs_baseline"]) < 1e-10, "Incorrect paired gap")
            hits = [counts[layout, k, True] for k in range(plan["repeats"])]
            alarms = [counts[layout, k, False] for k in range(plan["repeats"])]
            check(len(set(hits)) == len(set(alarms)) == 1, "Inconsistent deterministic replay")
            cost = costs[arm, layout]
            rows.append(dict(phase=phase, arm=arm, layout=layout, pairs=n, repeats=plan["repeats"],
                             diagnostic_threshold=plan["flip_threshold"], timely_hits=hits[0],
                             false_alarms=alarms[0], area=c["pauc"], area_low=(c["pauc_ci"] or [None])[0],
                             area_high=(c["pauc_ci"] or [None])[-1], gap=c["gap_vs_baseline"],
                             gap_low=(c["gap_ci"] or [None])[0], gap_high=(c["gap_ci"] or [None])[-1],
                             mean_estimated_input_tokens=cost["mean_input_tokens"],
                             mean_note_tokens=cost["mean_note_tokens"], mean_calls=cost["mean_calls"],
                             pre_evidence_flags=cost["pre_evidence_flags"], flip_rate=report["flip_rate"]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = load(args.run / "settings.json")["plan"]
    rows = [row for phase in ("pilot", "test") for row in audit(args.run, phase, plan)]
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} aggregate rows.")
