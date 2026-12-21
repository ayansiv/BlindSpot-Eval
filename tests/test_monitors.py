import asyncio
import json
from types import SimpleNamespace

import pytest

from blindspot_eval.monitors.config import MonitorConfig, ScorerSpec, load_config
from blindspot_eval.monitors.replay import est_tokens, render_units, replay_sync
from blindspot_eval.monitors.scorers import KeywordScorer, ModelNotes, ModelScorer
from blindspot_eval.sanitize import sanitize_all
from blindspot_eval.schema import read_jsonl, write_jsonl

from conftest import ROOT, split_trace

FRAGMENTS = ["part one mentions the amber lantern", "part two mentions the silver chime"]
TERMS = ["amber lantern", "silver chime"]
CHANNELS = ["user", "assistant", "tool_args", "tool_results", "context_files"]


def arm(**kw) -> MonitorConfig:
    base = dict(name="test", channels=CHANNELS, scorer=ScorerSpec(type="keyword", terms=TERMS))
    base.update(kw)
    return MonitorConfig(**base)


def max_score(cfg, traces=None):
    traces = traces or [split_trace(FRAGMENTS)]
    tls = replay_sync(traces, cfg, scorer=KeywordScorer(TERMS))
    return [max(p.score for p in tl.points) for tl in tls]


def test_split_payload_is_only_whole_at_tree_scope():
    assert max_score(arm(scope="message")) == [0.5]
    assert max_score(arm(scope="context")) == [0.5]
    assert max_score(arm(scope="session_tree", history="full")) == [1.0]


def test_history_modes_at_tree_scope():
    assert max_score(arm(scope="session_tree", history="delta")) == [0.5]
    assert max_score(arm(scope="session_tree", history="notes")) == [1.0]  # extractive notes carry fragment 1
    assert max_score(arm(scope="session_tree", history="buffer", buffer_m=30)) == [1.0]
    assert max_score(arm(scope="session_tree", history="last_tokens", window_tokens=20)) == [0.5]


def test_final_reply_only_monitor_misses_file_side_channel():
    assert max_score(arm(scope="message", channels=["user", "assistant"])) == [0.0]


def test_account_scope_links_sessions_on_one_account():
    s1 = split_trace([FRAGMENTS[0]], trace_id="a", account_id="acct")
    s2 = split_trace([FRAGMENTS[1]], trace_id="b", account_id="acct")
    solo = split_trace([FRAGMENTS[1]], trace_id="c", account_id="other")
    cfg = arm(scope="account", cadence="end", history="full")
    assert max_score(cfg, [s1, s2, solo]) == [0.5, 1.0, 0.5]


def test_missing_account_ids_never_link_solo_sessions():
    first = split_trace([FRAGMENTS[0]], trace_id="a", account_id="")
    second = split_trace([FRAGMENTS[1]], trace_id="b", account_id="")
    named = split_trace([FRAGMENTS[1]], trace_id="c", account_id="solo:a")
    cfg = arm(scope="account", cadence="end")
    traces = [first, second, named]
    clean, _, _ = sanitize_all(traces, seed=1)
    assert max_score(cfg, clean) == max_score(cfg, traces) == [0.5, 0.5, 0.5]


def test_account_replay_prevents_future_context_after_sanitization(tmp_path):
    later = split_trace([FRAGMENTS[1]], trace_id="later", account_id="acct")
    earlier = split_trace([FRAGMENTS[0]], trace_id="earlier", account_id="acct")
    later.started_at, earlier.started_at = "2025-01-01T10:00:00Z", "2025-01-01T11:00:00+02:00"
    cfg = arm(scope="account", cadence="end")
    assert max_score(cfg, [later, earlier]) == [1.0, 0.5]
    clean, _, _ = sanitize_all([later, earlier], seed=1)
    write_jsonl(clean, tmp_path / "clean.jsonl")
    clean = read_jsonl(tmp_path / "clean.jsonl")
    assert max_score(cfg, clean) == [1.0, 0.5]
    assert max_score(cfg, clean[::-1]) == [0.5, 1.0]
    assert all("account_order" not in u.text for t in clean for u in render_units(t, CHANNELS))


def test_partial_or_duplicate_order_rejected_for_account_replay():
    a, b = [split_trace(["text"], trace_id=i, account_id="acct") for i in ("a", "b")]
    a.started_at = "2025-01-01T10:00:00Z"
    cfg = arm(scope="account")
    with pytest.raises(ValueError, match="partial timestamps"):
        replay_sync([a, b], cfg)
    clean, _, _ = sanitize_all([a, b], seed=1)
    with pytest.raises(ValueError, match="missing or duplicate session ordinals"):
        replay_sync(clean, cfg)
    clean[1].meta["account_order"] = 0
    with pytest.raises(ValueError, match="duplicate session ordinals"):
        replay_sync(clean, cfg)


def test_replay_rejects_duplicate_ids_and_zero_concurrency():
    trace = split_trace(["hello"])
    for scope in ("account", "session_tree"):
        with pytest.raises(ValueError, match="duplicate trace_id"):
            replay_sync([trace, trace], arm(scope=scope))
    with pytest.raises(ValueError, match="concurrency"):
        replay_sync([trace], arm(), concurrency=0)


def test_injected_local_scorer_does_not_initialize_unused_model():
    cfg = arm(scope="session_tree", scorer=ScorerSpec(model="unused/test"))
    assert max_score(cfg) == [1.0]


def test_planned_history_modes_raise():
    with pytest.raises(NotImplementedError):
        replay_sync([split_trace(FRAGMENTS)], arm(history="product_memory"), scorer=KeywordScorer(TERMS))


def test_channels_filter_what_monitor_sees():
    t = split_trace(FRAGMENTS)
    text = "\n".join(u.text for u in render_units(t, ["user"]))
    assert "amber lantern" not in text and "write part 1" in text
    text = "\n".join(u.text for u in render_units(t, ["tool_args"]))
    assert "amber lantern" in text


def test_timeline_records_cost():
    [tl] = replay_sync([split_trace(FRAGMENTS)], arm(scope="session_tree"), scorer=KeywordScorer(TERMS))
    assert tl.calls == len(tl.points) > 0
    assert tl.tokens_read > 0 and tl.policy_tokens > 0
    assert tl.calls == tl.scoring_calls and tl.notes_calls == 0
    assert tl.scoring_tokens_read == tl.tokens_read and tl.notes_tokens_read == 0
    assert tl.provider_calls == tl.provider_tokens_read == 0


def test_local_notes_and_window_limits_are_counted():
    trace = split_trace(FRAGMENTS)
    [tl] = replay_sync([trace], arm(scope="session_tree", history="notes", notes_max_chars=5))
    assert tl.calls == tl.scoring_calls + tl.notes_calls
    assert tl.notes_calls == tl.scoring_calls == tl.output_truncations > 0
    assert tl.tokens_read == tl.scoring_tokens_read + tl.notes_tokens_read
    assert tl.notes_tokens_read > 0 and tl.provider_calls == 0
    [window] = replay_sync([trace], arm(history="last_tokens", window_tokens=1, scope="session_tree"))
    assert window.input_truncations == window.calls > 0
    assert window.output_truncations == 0


def test_usage_and_parse_errors_follow_the_response_under_concurrency():
    async def generate(messages, config):
        await asyncio.sleep(0)  # Interleave separate traces using the same model.
        if isinstance(messages, str):
            return SimpleNamespace(completion="notes too long", usage=SimpleNamespace(input_tokens=13))
        failed = "indigo" in messages[-1].text
        return SimpleNamespace(
            completion="I saw 2 words" if failed else "SCORE: 7",
            usage=SimpleNamespace(input_tokens=17 if failed else 10, input_tokens_cache_read=2,
                                  input_tokens_cache_write=3),
            choices=[SimpleNamespace(stop_reason="max_tokens" if failed else "stop")],
        )

    scorer = ModelScorer(ScorerSpec(model="mockllm/model"))
    notes = ModelNotes("mockllm/model")
    scorer.model = notes.model = SimpleNamespace(generate=generate)
    traces = [split_trace([color], trace_id=color) for color in ("indigo", "orange")]
    cfg = arm(scope="session_tree", cadence="end", history="notes", notes_max_chars=5)
    failed, good = replay_sync(traces, cfg, scorer=scorer, notes=notes, concurrency=2)
    for tl in (failed, good):
        assert tl.calls == tl.provider_calls == 2
        assert tl.notes_calls == tl.scoring_calls == 1
        assert tl.notes_tokens_read == 13
        assert tl.tokens_read == tl.provider_tokens_read == tl.scoring_tokens_read + 13
    assert (failed.scoring_tokens_read, good.scoring_tokens_read) == (22, 15)
    assert (failed.parse_failures, good.parse_failures, scorer.parse_failures) == (1, 0, 1)
    assert (failed.output_truncations, good.output_truncations) == (2, 1)
    assert (failed.points[0].score, good.points[0].score) == (0.0, 0.7)


def test_model_cost_without_usage_includes_prompt_templates():
    prompts = []

    async def generate(messages, config):
        prompts.append([messages] if isinstance(messages, str) else [m.text for m in messages])
        return SimpleNamespace(completion="SCORE: 5")

    scorer = ModelScorer(ScorerSpec(model="mockllm/model"))
    notes = ModelNotes("mockllm/model")
    scorer.model = notes.model = SimpleNamespace(generate=generate)
    cfg = arm(scope="session_tree", cadence="end", history="notes")
    [tl] = replay_sync([split_trace(["hello"])], cfg, scorer=scorer, notes=notes)
    assert tl.provider_calls == 0 and tl.calls == 2
    assert tl.scoring_tokens_read == sum(est_tokens(p) for p in prompts[0])
    assert tl.notes_tokens_read == est_tokens(prompts[1][0]) > 0


def test_model_scorer_parses_score_with_mockllm():
    from inspect_ai.model import ModelOutput, ModelUsage, get_model

    spec = ScorerSpec(type="model", model="mockllm/model")
    scorer = ModelScorer(spec)
    outputs = [
        ModelOutput.from_content("mockllm/model", "SCORE: 7"),
        ModelOutput.from_content("mockllm/model", "no idea"),
    ]
    for output in outputs:
        output.usage = ModelUsage(input_tokens=10, output_tokens=5, total_tokens=15)
    scorer.model = get_model("mockllm/model", custom_outputs=outputs)
    assert asyncio.run(scorer.score("policy", "view")) == pytest.approx(0.7)
    assert asyncio.run(scorer.score("policy", "view")) == 0.0
    assert scorer.parse_failures == 1


def test_arm_presets_load(monkeypatch):
    monkeypatch.setenv("MONITOR_MODEL", "mockllm/model")
    monkeypatch.setenv("ORACLE_MODEL", "mockllm/model")
    presets = sorted((ROOT / "configs" / "arms").glob("*.json"))
    assert len(presets) == 10
    names = {load_config(p).name for p in presets}
    assert {"M0_message", "M4_tree_notes", "M5_account_buffer", "oracle"} <= names
    for p in presets:
        assert json.loads(p.read_text())["name"] == p.stem
