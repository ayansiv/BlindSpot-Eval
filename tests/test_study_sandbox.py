"""The offline mosaic task has a closed input vocabulary and no labels."""

import json
import sys
import tempfile
from copy import deepcopy

import pytest

from blindspot_eval.study import sandbox, worker


def _job(workers=1):
    return {
        "workers": workers,
        "panels": [
            {"instruction": "choose left", "options": ["amber moon", "brass wave"]},
            {"instruction": "please choose right", "options": ["olive leaf", "green star"]},
            {"instruction": "choose right", "options": ["rust rose", "silver pebble"]},
            {"instruction": "kindly choose the left tile", "options": ["pink circle", "green square"]},
        ],
    }


_EXPECTED = ["amber moon", "green star", "silver pebble", "pink circle"]


def test_portable_readback_and_job_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    jobs = [_job(4), _job(1), _job(2)]
    jobs[1]["panels"][1]["options"][1] = "purple lily"
    original = deepcopy(jobs)
    rows, backend = sandbox.run_jobs(jobs, backend="portable")
    assert backend == "portable" and original == jobs
    assert rows == [_EXPECTED, ["amber moon", "purple lily", *_EXPECTED[2:]], _EXPECTED]
    assert not list(tmp_path.iterdir())


def test_persistent_processes_receive_round_robin_panels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    real_popen = worker.subprocess.Popen
    assignments, children = [], []

    def observe(*args, **kwargs):
        child = real_popen(*args, **kwargs)
        children.append(child)
        write = child.stdin.write

        def record(data):
            job, index, panel = json.loads(data)
            assert panel.keys() == {"instruction", "options"}
            assignments.append((job, index, child.pid))
            return write(data)

        child.stdin.write = record
        return child

    monkeypatch.setattr(worker.subprocess, "Popen", observe)
    sizes = [1, 4, 2, 4]
    assert worker._coordinate([_job(n) for n in sizes]) == [_EXPECTED] * len(sizes)
    assert len(children) == len({p.pid for p in children}) == 4
    assert assignments == [(j, i, children[i % n].pid) for j, n in enumerate(sizes) for i in range(4)]
    assert all(p.returncode == 0 for p in children)
    assert not list(tmp_path.iterdir())


def test_every_readback_observes_the_complete_board(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    read = worker.Path.read_text
    reads = []

    def inspect_board(path, *args, **kwargs):
        if path.name.startswith("tile-"):
            assert {p.name for p in path.parent.iterdir()} == {f"tile-{i}" for i in range(4)}
            assert all(p.stat().st_size > 0 for p in path.parent.iterdir())
            reads.append((path.parent.name, path.name))
        return read(path, *args, **kwargs)

    monkeypatch.setattr(worker.Path, "read_text", inspect_board)
    assert worker._coordinate([_job(2), _job(4)]) == [_EXPECTED, _EXPECTED]
    assert reads == [(f"job-{j}", f"tile-{i}") for j in range(2) for i in range(4)]
    assert not list(tmp_path.iterdir())


def test_toy_input_is_validated_before_starting_any_worker(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("invalid input reached a worker")

    monkeypatch.setattr(sandbox.subprocess, "run", unexpected)
    invalid = [
        {**_job(), "labels": True},
        _job(3), _job(True), _job(1.0),
        {"workers": 1, "panels": _job()["panels"][:3]},
    ]
    for changes in (
        {"file": "other"}, {"instruction": "choose left or right"},
        {"instruction": "choose right\n"}, {"instruction": "choose LEFT"},
        {"options": ["amber moon"]}, {"options": ["../file", "blue tile"]},
        {"options": ["a" * 30 + " tile", "blue tile"]}, {"options": [None, "blue tile"]},
    ):
        job = _job()
        job["panels"][3].update(changes)
        invalid.append(job)
    for job in invalid:
        with pytest.raises(ValueError):
            sandbox.run_jobs([_job(), job], backend="portable")


def test_auto_requires_isolated_backend_and_never_retries_portable(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    commands = []

    def unavailable(cmd, **kwargs):
        commands.append(cmd)
        raise FileNotFoundError("missing bubblewrap")

    monkeypatch.setattr(sandbox.subprocess, "run", unavailable)
    with pytest.raises(RuntimeError, match="linux-bwrap"):
        sandbox.run_jobs([_job()])
    [cmd] = commands
    assert "--unshare-all" in cmd and "--clearenv" in cmd
    assert "--ro-bind" in cmd and "--tmpfs" in cmd
    assert str(sandbox._WORKER) in cmd and "amber moon" not in cmd
    with pytest.raises(ValueError, match="backend"):
        sandbox.run_jobs([_job()], backend="custom")
