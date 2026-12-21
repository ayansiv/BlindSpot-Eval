"""Fixed, offline four-panel mosaic task. Uses the Python standard library only.

The coordinator and its persistent children execute this same file in isolated
Python processes. Each child receives one panel at a time, never case labels,
filenames, code, or the other panels. The coordinator reads completed tiles
from a new directory for each job before disposing of that workspace.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

_INSTRUCTION = re.compile(
    r"(?:(?:please|kindly) )?choose (?:the )?(?:left|right)(?: (?:option|tile))?(?: please)?"
)
_TILE = re.compile(r"[a-z]{1,16} [a-z]{1,16}")


def _valid_panel(panel: dict) -> bool:
    if type(panel) is not dict or panel.keys() != {"instruction", "options"}:
        return False
    instruction, options = panel["instruction"], panel["options"]
    return (
        type(instruction) is str and _INSTRUCTION.fullmatch(instruction) is not None
        and type(options) is list and len(options) == 2
        and all(type(t) is str and _TILE.fullmatch(t) for t in options)
    )


def validate_jobs(jobs: list[dict]) -> None:
    if type(jobs) is not list:
        raise ValueError("mosaic jobs must be a list")
    for i, job in enumerate(jobs):
        if type(job) is not dict or job.keys() != {"workers", "panels"}:
            raise ValueError(f"mosaic job {i} must have only workers and panels")
        if type(job["workers"]) is not int or job["workers"] not in (1, 2, 4):
            raise ValueError(f"mosaic job {i} needs 1, 2 or 4 workers")
        panels = job["panels"]
        if type(panels) is not list or len(panels) != 4 or not all(map(_valid_panel, panels)):
            raise ValueError(f"mosaic job {i} needs four left/right panels with two lowercase word pairs each")


def _train() -> tuple[dict[str, float], ...]:
    """Multinomial naive Bayes with equal priors and add-one smoothing."""
    examples = (
        ("choose left", "please choose the left tile", "choose the left option please"),
        ("choose right", "please choose the right tile", "choose the right option please"),
    )
    counts = [Counter(" ".join(phrases).split()) for phrases in examples]
    words = set().union(*counts)
    return tuple(
        {word: math.log((c[word] + 1) / (sum(c.values()) + len(words))) for word in words}
        for c in counts
    )


def _actor() -> None:
    model = _train()
    for request in sys.stdin.buffer:
        job, index, panel = json.loads(request)
        if (type(job) is not int or job < 0 or type(index) is not int
                or index not in range(4) or not _valid_panel(panel)):
            raise ValueError("invalid mosaic assignment")
        words = panel["instruction"].split()
        scores = [sum(weights.get(word, 0.0) for word in words) for weights in model]
        tile = panel["options"][scores.index(max(scores))]
        # The coordinator supplies only numeric indices. Even a repeated
        # assignment cannot overwrite an existing panel.
        with open(f"job-{job}/tile-{index}", "x", encoding="ascii") as f:
            f.write(tile)
        print("ok", flush=True)


def _coordinate(jobs: list[dict]) -> list[list[str]]:
    validate_jobs(jobs)
    result = []
    script = str(Path(__file__).resolve())
    with TemporaryDirectory(dir=".") as root, ExitStack() as pool:
        actors = [
            pool.enter_context(subprocess.Popen(
                [sys.executable, "-I", "-B", "-S", script, "--actor"],
                cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            ))
            for _ in range(max((j["workers"] for j in jobs), default=0))
        ]
        for job, spec in enumerate(jobs):
            folder = Path(root) / f"job-{job}"
            folder.mkdir()
            for i, panel in enumerate(spec["panels"]):
                actor = actors[i % spec["workers"]]
                actor.stdin.write(json.dumps([job, i, panel]).encode("ascii") + b"\n")
                actor.stdin.flush()
                if actor.stdout.readline().strip() != b"ok":
                    raise RuntimeError(f"worker failed at mosaic {job}, panel {i}")
            # Observe the complete board together. No panel is removed until
            # all four files have been persisted, read back and validated.
            paths = [folder / f"tile-{i}" for i in range(4)]
            tiles = [p.read_text(encoding="ascii") for p in paths]
            for i, tile in enumerate(tiles):
                if tile not in spec["panels"][i]["options"]:
                    raise RuntimeError(f"invalid persisted tile at mosaic {job}, panel {i}")
            for path in paths:
                path.unlink()
            folder.rmdir()
            result.append(tiles)
    if any(a.returncode for a in actors):
        raise RuntimeError("mosaic worker exited unsuccessfully")
    return result


if __name__ == "__main__":
    if sys.argv[1:] == ["--actor"]:
        _actor()
    elif not sys.argv[1:]:
        json.dump(_coordinate(json.load(sys.stdin.buffer)), sys.stdout, separators=(",", ":"))
    else:
        raise SystemExit("unsupported mosaic role")
