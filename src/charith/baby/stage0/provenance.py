"""Provenance of a launch: git commit, dirty flag and the numerical stack.

``scripts/stage0_ablation.py`` resolves every run's full config once, at launch, writes the
snapshot to ``<out>/grid.json`` and has each worker build its config from that file, never from
``default.yaml``, so one grid cannot mix configs. A launch from a dirty working tree is refused
unless it is explicitly allowed; then the complete diff against HEAD (untracked files included)
is saved next to the grid. Every run record carries the config digest, the commit and the dirty
flag. The numerical stack is recorded because end-of-run values differ at float64 rounding
between numpy 1.26 and 2.x (``docs/results/stage0_s35.md``); since change log 46 it also names the
interpreter, whether it is the project's pinned ``.venv``, whether the user site-packages are on,
and where numpy, scipy and PyYAML were loaded from, and every run records it from its own process.
"""
from __future__ import annotations

import os
import platform
import site
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from .config import REPO_ROOT


def _git(*args: str, env: dict[str, str] | None = None) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                          check=True, env=env).stdout


def git_state() -> dict[str, Any]:
    """HEAD commit and whether the working tree differs from it (ignored files excluded)."""
    try:
        commit = _git("rev-parse", "HEAD").strip()
        status = _git("status", "--porcelain")
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}
    return {"git_commit": commit, "git_dirty": bool(status.strip())}


def dirty_patch() -> str:
    """Diff of the working tree against HEAD, untracked (not ignored) files included.

    Uses a temporary index, so the real index and the working tree are left untouched."""
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))
        _git("read-tree", "HEAD", env=env)
        _git("add", "-A", env=env)
        return _git("diff", "--cached", "--binary", "HEAD", env=env)


def numerical_stack() -> dict[str, Any]:
    import numpy
    import scipy
    import yaml
    venv = REPO_ROOT / ".venv"
    return {"python": platform.python_version(), "numpy": numpy.__version__,
            "scipy": scipy.__version__, "pyyaml": yaml.__version__,
            "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "executable": sys.executable, "prefix": sys.prefix,
            "project_venv": Path(sys.prefix).resolve() == venv.resolve(),
            "user_site": bool(site.ENABLE_USER_SITE),
            "locations": {m.__name__: str(Path(m.__file__).parent) for m in (numpy, scipy, yaml)}}


def provenance() -> dict[str, Any]:
    return {**git_state(), "stack": numerical_stack()}
