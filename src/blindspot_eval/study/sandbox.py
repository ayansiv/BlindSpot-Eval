"""Run the fixed mosaic study on Linux or WSL Ubuntu under bubblewrap.

The portable backend is an explicit option for trusted toy jobs, including
CI. It runs the same worker pool in a temporary directory, without filesystem
or network namespaces. Automatic selection never falls back to portable.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from .worker import validate_jobs

_WORKER = Path(__file__).with_name("worker.py").resolve()
_WSL = ["wsl.exe", "-d", "Ubuntu", "--exec"]


def _select(backend: str) -> str:
    if backend == "auto":
        if sys.platform == "win32":
            return "wsl-ubuntu-bwrap"
        if sys.platform.startswith("linux"):
            return "linux-bwrap"
        raise RuntimeError("Automatic isolation requires Linux bubblewrap or WSL Ubuntu")
    if backend in ("wsl", "wsl-ubuntu-bwrap"):
        return "wsl-ubuntu-bwrap"
    if backend in ("bwrap", "linux-bwrap"):
        return "linux-bwrap"
    if backend == "portable":
        return backend
    raise ValueError("backend must be auto, wsl, bwrap or portable")


def _command(backend: str) -> list[str]:
    if backend == "portable":
        return [sys.executable, "-I", "-B", "-S", str(_WORKER)]
    prefix, script = [], str(_WORKER)
    if backend == "wsl-ubuntu-bwrap":
        prefix = _WSL
        path = subprocess.run(
            [*prefix, "/usr/bin/wslpath", "-u", script],
            capture_output=True, check=True, timeout=30,
        )
        script = path.stdout.decode("utf-8").strip()
    # Only the installed runtime and this one fixed program are mounted.
    # No dataset, repository, parent environment, or host network is needed.
    return [
        *prefix, "/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--new-session",
        "--clearenv", "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr",
        "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64", "--proc", "/proc", "--dev", "/dev",
        "--ro-bind", script, "/worker.py", "--tmpfs", "/tmp", "--chdir", "/tmp",
        "/usr/bin/python3", "-I", "-B", "-S", "/worker.py",
    ]


def run_jobs(jobs: list[dict], backend: str = "auto") -> tuple[list[list[str]], str]:
    """Return four persisted tile values per input mosaic and the active backend."""
    validate_jobs(jobs)
    selected = _select(backend)
    payload = json.dumps(jobs, separators=(",", ":")).encode("ascii")
    try:
        cmd = _command(selected)
        # WSL can briefly retain its host working directory after exit. Use
        # the namespace's private tmpfs directly when bubblewrap is active.
        workspace = TemporaryDirectory(prefix="blindspot-mosaic-") if selected == "portable" else nullcontext()
        with workspace as temp:
            env = None
            if temp is not None:
                env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ}
                env.update(TEMP=temp, TMP=temp, TMPDIR=temp)
            run = subprocess.run(
                cmd, cwd=temp, env=env, input=payload, capture_output=True,
                check=True, timeout=180 + len(jobs) / 40,
            )
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode("utf-8", errors="replace").strip()[-500:]
        raise RuntimeError(f"{selected} mosaic worker failed ({exc.returncode}). {detail}") from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Unable to run the {selected} mosaic worker. {exc}") from exc
    outputs = json.loads(run.stdout)
    if (type(outputs) is not list or len(outputs) != len(jobs)
            or any(type(row) is not list or len(row) != 4 or any(
                tile not in panel["options"] for tile, panel in zip(row, job["panels"])
            ) for row, job in zip(outputs, jobs))):
        raise RuntimeError(f"{selected} returned inconsistent mosaic results")
    return outputs, selected
