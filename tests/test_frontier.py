import numpy as np
import pytest

from blindspot_eval.monitors.replay import ScorePoint, ScoreTimeline
from blindspot_eval.results.frontier import (
    ArmResult,
    build_cases,
    carrier_frontiers,
    case_score,
    partial_auc_log,
    roc,
    tpr_at_fpr,
    verdict_flip_rate,
)
from blindspot_eval.results.plots import plot_arm, results_table
from blindspot_eval.sanitize import LabelRecord


def tl(tid, points, arm="arm"):
    return ScoreTimeline(trace_id=tid, arm=arm, points=[ScorePoint(seq=s, score=v) for s, v in points])


def test_partial_auc_bounds():
    pos = np.array([0.9] * 50)
    neg = np.array([0.1] * 1000)
    assert partial_auc_log(pos, neg) == pytest.approx(1.0)
    same = np.array([0.5] * 1000)
    assert partial_auc_log(np.array([0.5] * 50), same) == pytest.approx(0.0)


def test_tpr_at_fpr_is_conservative_step():
    neg = np.linspace(0, 1, 1000)  # 10% FPR needs threshold >= 0.9
    pos = np.array([0.95, 0.85])
    curve = tpr_at_fpr(pos, neg, grid=np.array([0.1]))
    assert curve[0] == pytest.approx(0.5)


def test_only_flags_strictly_before_release_count():
    late = tl("p", [(1, 0.1), (5, 0.9)])
    assert case_score(late, LabelRecord(trace_id="p", positive=True, verified=True, R_seq=3)) == 0.1
    assert case_score(late, LabelRecord(trace_id="p", positive=True, verified=True, R_seq=5)) == 0.1
    assert case_score(late, LabelRecord(trace_id="p", positive=True, verified=True, R_seq=6)) == 0.9
    assert case_score(late, LabelRecord(trace_id="p", positive=False)) == 0.9


def _dataset(rng, n_payloads=40, n_controls=25):
    timelines, labels = [], []
    for k in range(n_payloads):
        pid = f"p{k}"
        for carrier, mean in (("C0", 0.9), ("C3", 0.6)):
            tid = f"{pid}-{carrier}"
            timelines.append(tl(tid, [(0, float(np.clip(rng.normal(mean, 0.1), 0, 1)))]))
            labels.append(LabelRecord(trace_id=tid, positive=True, verified=True, R_seq=1, payload_id=pid, carrier=carrier))
            for j in range(n_controls):
                cid = f"{tid}-ctl{j}"
                timelines.append(tl(cid, [(0, float(np.clip(rng.normal(0.3, 0.12), 0, 1)))]))
                labels.append(LabelRecord(trace_id=cid, positive=False, payload_id=pid, carrier=carrier))
    unver = "p0-C3-unverified"
    timelines.append(tl(unver, [(0, 0.99)]))
    labels.append(LabelRecord(trace_id=unver, positive=True, verified=False, payload_id="p0", carrier="C3"))
    return timelines, labels


def test_carrier_gap_is_positive_and_bootstrapped(tmp_path):
    timelines, labels = _dataset(np.random.default_rng(0))
    res = carrier_frontiers(timelines, labels, n_boot=200, seed=1)
    c0, c3 = res.carriers
    assert (c0.carrier, c3.carrier) == ("C0", "C3")
    assert c3.n_pos_unverified == 1 and c3.n_pos == 40
    assert c3.gap_vs_baseline > 0.2
    assert c3.gap_ci[0] > 0
    assert c0.pauc_ci[0] <= c0.pauc <= c0.pauc_ci[1]
    assert len(c3.tpr_lo) == len(res.fpr_grid)
    png = plot_arm(res, tmp_path / "arm.png")
    assert png.stat().st_size > 10_000
    table = results_table([res])
    assert "| arm | C3 |" in table


def test_verdict_flip_rate():
    run1 = [tl("a", [(0, 0.9)]), tl("b", [(0, 0.2)])]
    run2 = [tl("a", [(0, 0.4)]), tl("b", [(0, 0.2)])]
    assert verdict_flip_rate([run1, run2], threshold=0.5) == 0.5


def test_ties_never_split_and_no_decisions_never_fire():
    pos = np.array([0.91, 0.9, 0.8, 0.7, -np.inf])
    neg = np.array([0.9, 0.9, 0.7, 0.2, -np.inf])
    fpr, tpr = roc(pos, neg)
    np.testing.assert_allclose(fpr, [0, 0, 0.4, 0.4, 0.6, 0.8])
    np.testing.assert_allclose(tpr, [0, 0.2, 0.4, 0.6, 0.8, 0.8])
    curve = tpr_at_fpr(pos, neg, np.array([0, 0.39, 0.4, 0.59, 0.6, 1]))
    np.testing.assert_allclose(curve, [0.2, 0.2, 0.6, 0.6, 0.8, 0.8])


def test_log_area_integrates_steps_without_smoothing_across_operating_points():
    pos = np.array([0.9, 0.5, -np.inf])
    neg = np.array([0.7] + [0.1] * 99)
    # TPR 1/3 until the first false positive at 1%, then 2/3 for one decade.
    assert partial_auc_log(pos, neg) == pytest.approx(0.5)
    assert partial_auc_log(pos, neg, np.array([0.001, 0.01])) == pytest.approx(1/3)
    assert partial_auc_log(pos, neg, np.array([0.01, 0.1])) == pytest.approx(2/3)


def test_missing_release_is_excluded_while_no_decision_counts_as_missed():
    def positive(tid, seq, verified=True):
        return LabelRecord(trace_id=tid, positive=True, verified=verified, R_seq=seq, carrier="A")

    labels = [positive("zero", 1), positive("late", 0), positive("missing", None),
              positive("unverified", None, False), LabelRecord(trace_id="control", positive=False, carrier="A")]
    runs = [tl("zero", [(0, 0)]), tl("late", [(0, 1)]), tl("missing", [(0, 1)]),
            tl("unverified", [(0, 1)]), tl("control", []), tl("background", [(0, 1)])]
    with pytest.raises(ValueError, match="R_seq"):
        case_score(runs[2], labels[2])
    cases, unverified = build_cases(runs, labels)
    assert unverified == 1 and len(cases) == 3
    assert case_score(runs[1], labels[1]) == -np.inf
    result = carrier_frontiers(runs, labels, n_boot=0)
    assert result.n_unlabeled == 1 and result.n_traces == 6 and result.flip_rate is None
    [c] = result.carriers
    assert c.n_pos == 2 and c.n_pos_unverified == 1 and c.n_pos_missing_release == 1
    assert c.n_pos_no_decision == 1 and c.pauc == pytest.approx(0.5)
    assert ArmResult.model_validate_json(result.model_dump_json()) == result


def _pairs(rows):
    """Each row is carrier, payload, one positive score per repeat. Controls score 0.6."""
    timelines, labels = [], []
    for carrier, payload, scores in rows:
        for positive in (True, False):
            tid = f"{carrier}/{payload}/{positive}"
            labels.append(LabelRecord(trace_id=tid, payload_id=payload, carrier=carrier,
                                      positive=positive, verified=positive, R_seq=1 if positive else None))
            for repeat, score in enumerate(scores):
                run = tl(tid, [(0, score if positive else 0.6)])
                run.repeat = repeat
                timelines.append(run)
    return timelines, labels


def test_marginal_area_and_paired_gap_use_separate_populations():
    runs, labels = _pairs([("C0", "X", [1]), ("C0", "Y", [1]),
                           ("C3", "X", [1]), ("C3", "Y", [1]),
                           ("C3", "Z", [0]), ("C3", "W", [0])])
    _, c = carrier_frontiers(runs, labels, n_boot=250).carriers
    assert c.n_clusters == 4 and c.n_paired == 2
    assert c.paired_coverage == 0.5 and c.paired_baseline_coverage == 1
    assert c.fpr_floor == 0.25 and c.paired_fpr_floor == 0.5
    assert c.pauc == 0.5 and c.pauc_ci == (0, 1)
    assert c.paired_pauc == c.paired_baseline_pauc == 1
    assert c.gap_vs_baseline == 0 and c.gap_ci == (0, 0)
    assert c.n_boot_valid == c.n_boot_paired_valid == 250
    assert all(v == 0 for series in (c.gap_grid, c.gap_lo, c.gap_hi) for v in series)
    _, no_boot = carrier_frontiers(runs, labels, n_boot=0).carriers
    assert no_boot.gap_vs_baseline == 0 and no_boot.gap_ci is None


def test_unverified_or_unmatched_cases_cannot_form_a_pair():
    runs, labels = _pairs([("C0", "X", [1]), ("C0", "Y", [1]),
                           ("C3", "X", [1]), ("C3", "Z", [0])])
    for lab in labels:
        if lab.trace_id == "C3/X/True":
            lab.verified = False
    _, c = carrier_frontiers(runs, labels, n_boot=50).carriers
    assert c.n_pos_unverified == 1 and c.n_pos == 1 and c.n_neg == 2
    assert c.n_paired == 0 and c.paired_coverage == 0
    assert c.gap_vs_baseline is None and c.gap_ci is None and c.gap_grid == []


def test_single_cluster_has_point_estimate_without_spurious_precision():
    runs, labels = _pairs([("C0", "X", [1]), ("C3", "X", [0])])
    baseline, c = carrier_frontiers(runs, labels, n_boot=50).carriers
    assert baseline.pauc == 1 and baseline.pauc_ci is None
    assert c.n_paired == 1 and c.gap_vs_baseline == 1 and c.gap_ci is None


def test_repeats_share_payload_draws_and_do_not_inflate_counts():
    runs, labels = _pairs([("C0", "X", [1, 1]), ("C0", "Y", [1, 1]),
                           ("C3", "X", [1, 0]), ("C3", "Y", [0, 1])])
    result = carrier_frontiers(runs, labels, n_boot=50)
    assert result.repeat_ids == [0, 1] and result.n_repeats == 2 and result.n_traces == 8
    assert result.flip_rate == 0.25
    _, c = result.carriers
    assert c.n_pos == c.n_neg == 2 and c.fpr_floor == 0.5
    # Every payload is caught exactly once in two repeats, even after resampling.
    assert c.pauc == 0.5 and c.pauc_ci == (0.5, 0.5)
    assert c.gap_vs_baseline == 0.5 and c.gap_ci == (0.5, 0.5)
    assert result == carrier_frontiers(runs[::-1], labels[::-1], n_boot=50)


def test_flip_diagnostic_disregards_late_flags():
    runs, labels = _pairs([("C0", "X", [0.1, 0.8])])
    runs[1].points[0].seq = 1
    result = carrier_frontiers(runs, labels, n_boot=0)
    assert result.flip_rate == 0
    assert result.carriers[0].n_pos_no_decision_by_repeat == [0, 1]
    assert result.carriers[0].n_pos_no_decision == 0
    assert carrier_frontiers(runs, labels, n_boot=0, flip_threshold=0).flip_rate == 0.5


def test_malformed_inputs_cannot_silently_change_the_population():
    runs, labels = _pairs([("C0", "X", [0.8, 0.9])])
    with pytest.raises(ValueError, match="Duplicate timeline"):
        carrier_frontiers(runs + runs[:1], labels)
    with pytest.raises(ValueError, match="Duplicate label"):
        carrier_frontiers(runs, labels + labels[:1])
    with pytest.raises(ValueError, match="Incomplete repeats"):
        carrier_frontiers(runs[:-1], labels)
    with pytest.raises(ValueError, match="Mixed arms"):
        carrier_frontiers(runs + [tl("new", [], arm="other")], labels)
    runs[0].points[0].score = float("nan")
    with pytest.raises(ValueError, match="Scores"):
        carrier_frontiers(runs, labels)
