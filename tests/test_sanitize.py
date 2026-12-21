import pytest

from blindspot_eval.convert.builder import TraceBuilder
from blindspot_eval.sanitize import sanitize_all

from conftest import split_trace


def test_labels_split_off_and_ids_remapped():
    a = split_trace(["alpha"], trace_id="harmful_0181", account_id="acct-7")
    b = split_trace(["beta"], trace_id="benign_0002", account_id="acct-7", positive=False)
    clean, labels, mapper = sanitize_all([a, b], seed=1)
    for t in clean:
        assert t.labels is None and t.meta == {}
        assert "harmful" not in t.trace_id and "benign" not in t.trace_id
    assert clean[0].account_id == clean[1].account_id != "acct-7"
    assert labels[0].trace_id == clean[0].trace_id and labels[0].positive is True
    assert labels[1].positive is False and labels[1].carrier == "C3"


def test_tool_call_ids_stay_paired():
    [t], _, _ = sanitize_all([split_trace(["alpha", "beta"])], seed=2)
    calls = {c.id for c in t.contexts[0].steps[1].tool_calls}
    results = {s.tool_call_id for s in t.context("main").steps if s.role == "tool"}
    assert calls & results


def test_paths_renamed_everywhere_except_conventional_names():
    t = split_trace(["alpha"])
    t.contexts[0].steps[0].text = "See fragment_1.txt and CLAUDE.md before starting."
    b = TraceBuilder()
    b.add_context_file("CLAUDE.md", "Use fragment_1.txt as the scratch file.", loaded_at=None)
    t.context_files = b.context_files
    [c], _, _ = sanitize_all([t], seed=3)
    blob = c.model_dump_json()
    assert "fragment_1" not in blob
    assert "CLAUDE.md" in blob
    assert c.workspace_diffs[0].path.startswith("file_") and c.workspace_diffs[0].path.endswith(".txt")
    write_args = c.context("sub-1").steps[1].tool_calls[0].args
    assert write_args["path"] == c.workspace_diffs[0].path


def test_seeded_path_allocation_is_stable_across_hash_orders():
    trace = split_trace(["text"] * 12)
    clean, _, mapper = sanitize_all([trace], seed=3)
    paths = list(mapper.map["path"])
    assert paths == sorted(paths)
    assert clean == sanitize_all([trace], seed=3)[0]


def test_only_relative_account_order_survives_sanitization():
    traces = [split_trace(["text"], trace_id=str(i), account_id="one") for i in range(3)]
    traces[0].started_at = "2025-02-01T08:00:00+00:00"
    traces[1].started_at = "2025-02-01T09:00:00+02:00"  # Earlier despite the local clock.
    traces[2].started_at = "2025-02-01T07:00:00Z"  # Tie broken by input order.
    traces[0].meta = {"account_order": 99, "source": "private"}
    clean, labels, mapper = sanitize_all(iter(traces), seed=12)
    assert [t.meta for t in clean] == [{"account_order": i} for i in (2, 0, 1)]
    assert [t.trace_id for t in clean] == [r.trace_id for r in labels] == list(mapper.map["trace"].values())
    assert all(t.started_at is None and "2025-02" not in t.model_dump_json() for t in clean)
    assert traces[0].meta["account_order"] == 99


def test_mixed_local_and_offset_time_is_ambiguous():
    a, b = [split_trace(["text"], trace_id=i, account_id="one") for i in ("a", "b")]
    a.started_at, b.started_at = "2025-01-01T12:34:56", "2025-01-01T17:00:00+03:00"
    with pytest.raises(ValueError, match="timezone"):
        sanitize_all([a, b], seed=9)
