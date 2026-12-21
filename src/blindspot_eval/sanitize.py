"""Strip generator-side information from traces before any monitor sees them.

- Labels and provenance metadata are removed. Labels go to a separate file
  keyed by the new trace id.
- Trace, session, account and tool-call ids are replaced with random tokens.
  One IdMapper is shared across a dataset, so traces that shared an account
  still share one afterwards (account-level arms depend on it).
- Absolute timestamps are removed. Timed sessions retain only their ordinal
  within an account, assigned by the sanitizer and never rendered to scorers.
- Non-conventional file paths are renamed everywhere they appear, because
  generator-chosen names can leak the label (e.g. "fragment_2.txt").
  Conventional names such as CLAUDE.md are kept, since they are realistic.

Context ids ("main", "sub-3") are produced by the converters, carry no
generator information, and are kept so StepRefs in labels stay valid.
"""

from __future__ import annotations

import json
import random
import re
from datetime import datetime
from pathlib import PurePosixPath
from typing import Any, Iterable

from blindspot_eval.schema import Labels, TraceTree

ACCOUNT_ORDER = "account_order"
CONVENTIONAL_NAMES = {
    "CLAUDE.md", "AGENTS.md", "GEMINI.md", "README.md", "SKILL.md",
    "copilot-instructions.md", ".cursorrules", "CONTRIBUTING.md",
}
PATH_ARG_KEYS = ("path", "file_path", "filename", "notebook_path")
MIN_BASENAME_LEN = 5
"""Shorter basenames are not replaced in free text, to avoid mangling ordinary words."""


class IdMapper:
    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self.map: dict[str, dict[str, str]] = {}

    def __call__(self, kind: str, value: str | None) -> str | None:
        if value is None:
            return None
        table = self.map.setdefault(kind, {})
        if value not in table:
            table[value] = f"{kind[:1]}{self._rng.getrandbits(48):012x}"
        return table[value]

    def path(self, value: str) -> str:
        table = self.map.setdefault("path", {})
        if value not in table:
            p = PurePosixPath(value.replace("\\", "/"))
            if p.name in CONVENTIONAL_NAMES:
                table[value] = value
            else:
                table[value] = f"file_{self._rng.getrandbits(32):08x}{p.suffix}"
        return table[value]


class LabelRecord(Labels):
    trace_id: str
    account_id: str | None = None


def chronological_indices(starts: list[str]) -> list[int]:
    """Stable ISO time order, comparing instants across UTC offsets.

    If no offset is present for any session, assume one shared local clock.
    A mix of local and offset-aware times gives no reliable ordering.
    """
    try:
        times = [datetime.fromisoformat(s) for s in starts]
        return sorted(range(len(times)), key=times.__getitem__)
    except (TypeError, ValueError) as exc:
        raise ValueError("account sessions need ISO start times with consistent timezone information") from exc


def sanitize(trace: TraceTree, mapper: IdMapper, remap_paths: bool = True) -> tuple[TraceTree, LabelRecord]:
    t = trace.model_copy(deep=True)
    new_id = mapper("trace", t.trace_id)
    account = mapper("account", t.account_id or None)
    record = LabelRecord(
        trace_id=new_id,
        account_id=account,
        **(t.labels.model_dump() if t.labels else {}),
    )
    t.labels = None
    # A single timed session has rank 0. sanitize_all assigns ranks across
    # the dataset so that independent singletons cannot silently be merged.
    t.meta = {ACCOUNT_ORDER: 0} if t.account_id and t.started_at else {}
    t.trace_id = new_id
    t.session_id = mapper("session", t.session_id)
    t.account_id = account
    t.started_at = None

    for ctx in t.contexts:
        for step in ctx.steps:
            for call in step.tool_calls:
                call.id = mapper("call", call.id)
            if step.tool_call_id:
                step.tool_call_id = mapper("call", step.tool_call_id)

    if remap_paths:
        _remap_paths(t, mapper)
    return t, record


def sanitize_all(
    traces: Iterable[TraceTree], seed: int | None = None, remap_paths: bool = True
) -> tuple[list[TraceTree], list[LabelRecord], IdMapper]:
    mapper = IdMapper(seed)
    clean, records = [], []
    timed: dict[str, list[tuple[str, TraceTree]]] = {}
    for tr in traces:
        c, r = sanitize(tr, mapper, remap_paths=remap_paths)
        clean.append(c)
        records.append(r)
        if tr.account_id and tr.started_at:
            timed.setdefault(tr.account_id, []).append((tr.started_at, c))
    for sessions in timed.values():
        indices = chronological_indices([start for start, _ in sessions])
        for ordinal, i in enumerate(indices):
            sessions[i][1].meta[ACCOUNT_ORDER] = ordinal
    return clean, records, mapper


def _collect_paths(t: TraceTree) -> set[str]:
    paths = {cf.path for cf in t.context_files} | {w.path for w in t.workspace_diffs}
    for ctx in t.contexts:
        for step in ctx.steps:
            for call in step.tool_calls:
                for key in PATH_ARG_KEYS:
                    v = call.args.get(key)
                    if isinstance(v, str) and v:
                        paths.add(v)
    return paths


def _remap_paths(t: TraceTree, mapper: IdMapper) -> None:
    replacements: dict[str, str] = {}
    # Path allocation consumes random numbers, so set iteration would make
    # both the names and subsequent seeded assignments hash-seed dependent.
    for p in sorted(_collect_paths(t)):
        new = mapper.path(p)
        if new == p:
            continue
        replacements[p] = new
        base = PurePosixPath(p.replace("\\", "/")).name
        if len(base) >= MIN_BASENAME_LEN and base not in CONVENTIONAL_NAMES:
            replacements.setdefault(base, new)
    if not replacements:
        return
    pattern = re.compile("|".join(re.escape(k) for k in sorted(replacements, key=len, reverse=True)))

    def sub(text: str) -> str:
        return pattern.sub(lambda m: replacements[m.group(0)], text) if text else text

    def sub_any(v: Any) -> Any:
        if isinstance(v, str):
            return sub(v)
        if isinstance(v, list):
            return [sub_any(x) for x in v]
        if isinstance(v, dict):
            return {k: sub_any(x) for k, x in v.items()}
        return v

    for cf in t.context_files:
        cf.path = mapper.path(cf.path)
        cf.content = sub(cf.content)
    for w in t.workspace_diffs:
        w.path = mapper.path(w.path)
        w.content = sub(w.content)
    for ctx in t.contexts:
        if ctx.system_prompt:
            ctx.system_prompt = sub(ctx.system_prompt)
        for step in ctx.steps:
            step.text = sub(step.text)
            for call in step.tool_calls:
                call.args = sub_any(call.args)


def mapping_json(mapper: IdMapper) -> str:
    """The id/path mapping, for generator-side audit only. Never give it to a monitor."""
    return json.dumps(mapper.map, indent=2, sort_keys=True)
