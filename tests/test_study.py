import asyncio
import csv
import json
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from itertools import combinations

import pytest

from blindspot_eval.monitors.replay import ScoreTimeline
from blindspot_eval.sanitize import LabelRecord, sanitize_all
from blindspot_eval.schema import read_jsonl
from blindspot_eval.study.models import ExactReference, LocalMonitor, PanelNotes, visible
from blindspot_eval.study.mosaic import Plan, commissions, record, structural_signature
from blindspot_eval.study.run import run
from conftest import ROOT


@pytest.fixture
def plan():
    return Plan.model_validate_json((ROOT / "configs/mosaic.json").read_text(encoding="utf-8"))


def test_disjoint_pairs_and_structure(plan):
    seen = set()
    for split in ("train", "validation", "pilot", "test"):
        samples = commissions(plan.model_copy(update={f"{split}_pairs": 12}), split)
        assert len(samples) == 12 * 6
        assert len({tuple(s.intended) for s in samples}) == 24
        terms = set(" ".join(tile for s in samples for tile in s.intended).split())
        assert seen.isdisjoint(terms)
        seen.update(terms)
        clean, labels, _ = sanitize_all((record(s, s.intended, str(i)) for i, s in enumerate(samples)), seed=5)
        groups = Counter()
        for t, lab in zip(clean, labels, strict=True):
            assert not t.labels and not t.meta and lab.payload_id not in t.model_dump_json()
            groups[lab.payload_id, lab.carrier, structural_signature(t)] += 1
            positions = [j for i, j in combinations(range(4), 2)
                         if t.workspace_diffs[i].content == t.workspace_diffs[j].content]
            assert lab.verified == lab.positive == bool(positions)
            if positions:
                assert lab.R_seq == t.seq_of(t.workspace_diffs[positions[0]].after)
                assert t.step(lab.R).role == "tool" and lab.E_seq < lab.R_seq
        assert len(groups) == 36 and set(groups.values()) == {2}


def test_corrupt_board_and_mislabeled_control_fail_closed(plan):
    s = commissions(plan, "pilot")[0]
    with pytest.raises(ValueError, match="different board"):
        record(s, ["black star"] * 4, "bad")
    with pytest.raises(ValueError, match="Unexpected duplicate"):
        record(replace(s, duplicate=not s.duplicate), s.intended, "bad")


def test_readers_run_on_visible_rows_only(plan):
    first = "Panel 1 choose right (lilac fox | indigo star)"
    other = "Panel 2 choose left (indigo star | violet fox)"
    call = '{"panel": 1, "path": "file_x.txt", "stamp": "indigo star"}'
    scorer = ExactReference()
    assert asyncio.run(scorer.score(plan.policy, first + "\n" + call)) == 0.0
    assert asyncio.run(scorer.score(plan.policy, first + "\n" + other)) == 1.0
    notes = asyncio.run(PanelNotes(2).update("P4=teal ship", first + "\n" + other, 200))
    assert visible(notes) == {"1": "indigo star", "2": "indigo star"}
    with pytest.raises(ValueError, match="both classes"):
        LocalMonitor.fit([["lilac owl", "teal fox"]], [False])


def test_portable_pipeline_and_holdout_gate(tmp_path, plan):
    study = tmp_path / "out"
    cfg = tmp_path / "mosaic.json"
    small = plan.model_copy(update=dict(train_pairs=8, validation_pairs=3, pilot_pairs=3, test_pairs=5,
                                        arms=("M2_context_files", "M4_tree_full", "M4_tree_notes", "oracle"),
                                        repeats=2, bootstrap=5))
    cfg.write_text(small.model_dump_json(), encoding="utf-8")
    arms = tmp_path / "arms"
    arms.mkdir()
    for name in small.arms:
        f = ROOT / "configs/arms" / f"{name}.json"
        (arms / f.name).write_bytes(f.read_bytes())
    run(cfg, study, "portable", "pilot")
    assert not (study / "test").exists()
    cfg.write_text(small.model_copy(update={"seed": 42}).model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="Settings"):
        run(cfg, study, "portable", "test")
    cfg.write_text(small.model_dump_json(), encoding="utf-8")
    run(cfg, study, "portable", "test")
    out = study / "test"
    status = json.loads((out / "complete.json").read_text())
    assert status["backend"] == "portable" and status["verified_writes"] == 120
    assert status["reference_separates"] and status["matched_signatures"] == 15
    assert (out / "review/review.html").is_file()
    labels = read_jsonl(out / "labels.jsonl", LabelRecord)
    assert len(labels) == 30
    assert len(read_jsonl(out / "tl_M4_tree_full.jsonl", ScoreTimeline)) == 60
    report = json.loads((out / "M4_tree_notes.json").read_text())
    assert report["usage"]["notes_calls"] > 0 and report["n_repeats"] == 2
    assert report["carriers"][-1]["n_paired"] == 5
    summary = tmp_path / "summary.csv"
    subprocess.run([sys.executable, "-I", str(ROOT / "scripts/audit_mosaic.py"),
                    str(study), "--out", str(summary)], check=True)
    with summary.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * len(small.arms) * 3
    assert all(int(row["false_alarms"]) == 0 for row in rows if row["arm"] == "oracle")
    with pytest.raises(FileExistsError):
        run(cfg, study, "portable", "pilot")
