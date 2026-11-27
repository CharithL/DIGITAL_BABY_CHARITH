"""Change log 43-45: the receptor-output rule for the timing-shuffle delay L(b) recovers known
correlation lengths on synthetic streams, leaves out receptors whose output never changes, and,
with the world's rhythms regressed out, recovers the movement-driven length under a shared,
phase-locked breathing oscillation that keeps the raw rule from settling."""
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import stage0_r2_step4 as step4  # noqa: E402

REGION = np.repeat(np.arange(6), 8)          # synthetic layout: channels 8-15 are the torso (region 1)
DT, BREATH_HZ = 0.02, 0.8


def _segments(width: int, n: int = 30000, segments: int = 4, seed: int = 0, breath: float = 0.0) -> list[dict]:
    """Receptor outputs whose changes share, within each region, a driver correlated over exactly
    ``width`` steps (lag-0 correlation 0.5 between receptors); receptor 47 never changes. With
    ``breath`` > 0 the torso also carries a rectified 0.8 Hz oscillation in world time (the same
    phase in every bout), on during the middle two thirds of each segment."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(segments):
        dp = rng.normal(size=(n, 48))
        for r in range(6):
            w = rng.normal(size=n + width)
            dp[:, REGION == r] += (np.convolve(w, np.ones(width), "valid")[:n] / np.sqrt(width))[:, None]
        dp[:, 47] = 0.0
        R = np.vstack([np.zeros(48), np.cumsum(dp, axis=0)])
        t = 200_000 * k + np.arange(n + 1)                         # world-step index, jumps between segments
        on = (np.arange(n + 1) >= n // 6) & (np.arange(n + 1) < 5 * n // 6)
        if breath:
            osc = breath * np.abs(np.sin(2 * np.pi * BREATH_HZ * DT * t)) * on
            R[:, REGION == 1] += osc[:, None]
        out.append({"t": t, "R": R, "breathing": on, "walking": np.zeros(n + 1, bool)})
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


def test_breathing_regressed_out_recovers_the_movement_length(monkeypatch):
    segs = _segments(20, breath=60.0)
    monkeypatch.setattr(step4, "_segments", lambda run_dir: segs)
    raw = step4.receptor_L([("synthetic", REGION)], K=2000)["by_region"]["torso"]
    assert not raw["settled"]                                       # the phase-locked rhythm never fades
    reg = step4.RhythmRegression({"breathing": BREATH_HZ, "walking": 1.8}, DT)
    free = step4.receptor_L([("synthetic", REGION)], K=2000, transform=reg)["by_region"]
    assert free["torso"]["settled"] and free["torso"]["L"] == 100
    assert free["left_arm"]["L"] == 100                             # regions without the rhythm unchanged
    assert reg.r2()["torso"] > 0.8 and reg.r2()["left_arm"] < 0.01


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
