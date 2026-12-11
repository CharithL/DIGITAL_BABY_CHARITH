"""The same seed gives byte-identical logs, on the revision-1 loop and on the exposure ladder."""
import hashlib

import numpy as np
import pytest

from charith.baby.stage0.config import LEGACY_FLAGS, load_config
from charith.baby.stage0.run import run_stage0

LEGACY = {**LEGACY_FLAGS, "total_steps": 500}
LADDER = {"exposure": "test", "total_steps": 400,
          "params": {"interventions": {"session_steps": 300}, "probes": {"body_map": {"shuffles": 5}}}}


def _run(out, seed, over):
    run_stage0(load_config(overrides=over), seed=seed, out_dir=out)
    return out


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("over", [LEGACY, LADDER], ids=["legacy", "ladder"])
def test_same_seed_identical_logs(tmp_path, over):
    a = _run(tmp_path / "a", 7, over)
    b = _run(tmp_path / "b", 7, over)
    npz_a = sorted(p.name for p in a.glob("*.npz"))
    assert npz_a and npz_a == sorted(p.name for p in b.glob("*.npz"))
    for name in npz_a:
        with np.load(a / name) as za, np.load(b / name) as zb:
            assert za.files == zb.files
            for key in za.files:
                np.testing.assert_array_equal(za[key], zb[key])
        assert _digest(a / name) == _digest(b / name)
    for name in ("events.jsonl", "config.yaml", "metrics.json"):
        assert _digest(a / name) == _digest(b / name), name


@pytest.mark.parametrize("over", [LEGACY, LADDER], ids=["legacy", "ladder"])
def test_run_folder_is_complete(tmp_path, over):
    out = _run(tmp_path / "run", 1, over)
    for name in ("config.yaml", "events.jsonl", "metrics.json", "timing.json"):
        assert (out / name).exists(), name
    assert (out / "steps_00000.npz").exists()
