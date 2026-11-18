"""The same seed gives byte-identical logs."""
import hashlib

import numpy as np

from charith.baby.stage0.config import load_config
from charith.baby.stage0.run import run_stage0

STEPS = 500


def _run(out, seed):
    cfg = load_config(overrides={"total_steps": STEPS})
    run_stage0(cfg, seed=seed, out_dir=out)
    return out


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_same_seed_identical_logs(tmp_path):
    a = _run(tmp_path / "a", seed=7)
    b = _run(tmp_path / "b", seed=7)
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


def test_run_folder_is_complete(tmp_path):
    out = _run(tmp_path / "run", seed=1)
    for name in ("config.yaml", "events.jsonl", "metrics.json", "timing.json"):
        assert (out / name).exists(), name
    assert (out / "steps_00000.npz").exists()
