"""Change log 43-44: the receptor-output rule for the timing-shuffle delay L(b) recovers known
correlation lengths on synthetic streams, and leaves out receptors whose output never changes."""
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import stage0_r2_step4 as step4  # noqa: E402

REGION = np.repeat(np.arange(6), 8)


def _segments(width: int, n: int = 30000, segments: int = 4, seed: int = 0) -> list[np.ndarray]:
    """Receptor outputs whose changes share, within each region, a driver correlated over exactly
    ``width`` steps (lag-0 correlation 0.5 between receptors); receptor 47 never changes."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(segments):
        dp = rng.normal(size=(n, 48))
        for r in range(6):
            w = rng.normal(size=n + width)
            dp[:, REGION == r] += (np.convolve(w, np.ones(width), "valid")[:n] / np.sqrt(width))[:, None]
        dp[:, 47] = 0.0
        out.append(np.vstack([np.zeros(48), np.cumsum(dp, axis=0)]))
    return out


@pytest.mark.parametrize("width, L", [(1, 100), (20, 100), (300, 300)])
def test_receptor_rule_recovers_the_correlation_length(monkeypatch, width, L):
    segs = _segments(width)
    monkeypatch.setattr(step4, "_segments", lambda run_dir: segs)
    res = step4.receptor_L([("synthetic", REGION)], K=2000)
    pooled = res["pooled"]
    assert abs(pooled["C"]["0"] - 0.5) < 0.01
    assert pooled["settled"] and pooled["L"] == L
    assert pooled["threshold"] >= 2 * pooled["epsilon"]
    assert res["receptor_segments_left_out"] == len(segs)          # receptor 47, once per segment


def test_declared_rule_pools_every_episode(tmp_path):
    for k, lengths in enumerate(([10, 20, 30], [1000])):
        arrays = {}
        for r in step4.REGIONS:
            e = np.asarray(lengths if r == "torso" else [5], np.int64)
            arrays[f"physical_{r}"], arrays[f"physical_{r}_censored"] = e, np.r_[np.zeros(len(e) - 1, bool), [True]]
        d = tmp_path / f"run{k}"
        d.mkdir()
        np.savez(d / "contact_episodes.npz", **arrays)
    res = step4.declared_L([tmp_path / "run0", tmp_path / "run1"])
    pooled = np.r_[[10, 20, 30], [5] * 5, [1000], [5] * 5]
    assert res["p99_all"] == pytest.approx(np.percentile(pooled, 99)) and res["L"] == step4.round_up(res["p99_all"])
    assert res["n_episodes"] == pooled.size
