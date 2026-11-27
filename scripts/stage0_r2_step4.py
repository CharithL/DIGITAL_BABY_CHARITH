"""Revision 2, step 4 (change log 33, 40, 43): read a finished step-4 grid and report

* the womb-schedule targets T1-T7 (entry 40) for FULL, per seed and on the mean;
* contact statistics, physical and as the receptors report them, with adaptation on (FULL) and off
  (``no_receptor_adaptation``; entry 36);
* the timing-shuffle delay L measured two ways (entry 43): (a) the declared rule, (b) the
  receptor-output rule;
* the movement-to-contact latency per run (entry 38) and the runtime per run.

It changes nothing and freezes nothing::

    python scripts/stage0_r2_step4.py --grid runs/r2_step4 --out runs/r2_step4/step4.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401  (threads + path)
from stage0_ablation import config_from_snapshot
from charith.baby.stage0.log import load_steps, to_native
from charith.baby.stage0.seeds import SeedTree
from charith.baby.stage0.types import REGIONS, STATES
from charith.baby.stage0.world.womb import wall_scale
from charith.baby.stage0.world.world import World

AS, QR, WL = STATES
LAGS_SHOWN = (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 15000)


def round_up(x: float, unit: int = 100) -> int:
    return int(math.ceil(x / unit) * unit)


# --- T1-T7 (entry 40) -------------------------------------------------------------------------------
def schedule_targets(m: dict, cfg) -> dict:
    """Each target: the measured value(s) and whether it is met on this run."""
    s, c = m["schedule"], m["contacts"]
    P = cfg.p("womb_clock")
    out: dict = {}
    # T1 states: shares +-3 pp per regime; episode means +-20%; >= 70% of wake-like time at night
    nominal = {"early": {AS: 0.42, QR: 0.58, WL: 0.0}, "late": {AS: 0.60, QR: 0.30, WL: 0.10}}
    shares = {r: {k: s["regimes"][r][k] for k in STATES} for r in nominal}
    ok_shares = all(abs(shares[r][k] - nominal[r][k]) <= 0.03 for r in nominal for k in STATES)
    means = s.get("episode_mean_min", {})
    want = {f"early/{k}": float(v) for k, v in P["early"].items()}
    want.update({f"late/{k}": float(v) for k, v in P["late"].items()})
    ep = {k: means.get(k, float("nan")) for k in want}
    ok_ep = all(abs(ep[k] - want[k]) <= 0.2 * want[k] for k in want)
    night = s["wake_like_at_night"]
    out["T1"] = {"shares": shares, "nominal": nominal, "episode_mean_min": ep, "episode_target_min": want,
                 "wake_like_at_night": night,
                 "met": bool(ok_shares and ok_ep and (night >= 0.70 if cfg.maternal_day else True)),
                 "parts": {"shares": ok_shares, "episodes": ok_ep, "night": bool(night >= 0.70)}}
    # T2 movement
    f0, f1 = (float(v) for v in cfg.p("womb_motor.presence"))
    f = lambda g: f0 + (f1 - f0) * (g - 24.0) / 16.0
    narrow = {k: s["narrow"][k]["movement_present"] for k in ("24-26", "38-40")}
    ok_narrow = abs(narrow["24-26"] - f(25.0)) <= 0.02 and abs(narrow["38-40"] - f(39.0)) <= 0.02
    bins = s["bins"]
    pres = [b["movement_present"] for b in bins]
    tw = [b["twitches_per_30min_active_sleep"] for b in bins]
    gmh = [b["gm_per_hour"] for b in bins]
    gml = [b["gm_mean_s"] for b in bins]
    dec = lambda v: all(a > b for a, b in zip(v, v[1:]))
    inc = lambda v: all(a < b for a, b in zip(v, v[1:]))
    tw_mean = float(np.mean(tw))
    ok_tw = all(abs(x - tw_mean) <= 0.1 * tw_mean for x in tw) and s["twitch_onsets_outside_active_sleep"] == 0
    hours = s["movement_by_hour"]
    ok_hours = hours["18-24"] > hours["06-12"] if cfg.maternal_day else True
    out["T2"] = {"narrow": narrow, "f_bin_means": {"24-26": f(25.0), "38-40": f(39.0)},
                 "presence_by_bin": pres, "twitches_per_30min_as": tw, "twitches_outside_as":
                 s["twitch_onsets_outside_active_sleep"], "gm_per_hour": gmh, "gm_mean_s": gml,
                 "movement_by_hour": hours,
                 "met": bool(ok_narrow and dec(pres) and ok_tw and dec(gmh) and inc(gml) and ok_hours),
                 "parts": {"narrow": ok_narrow, "presence_decreasing": dec(pres), "twitches": ok_tw,
                           "gm_fewer": dec(gmh), "gm_longer": inc(gml), "evening_above_morning": ok_hours}}
    # T3 breathing: 37 +- 5% of time from 28 weeks, at 0.8 Hz (frequency tolerance +-0.02 Hz: mine)
    share, hz = s["breathing_share_from_28_weeks"], s["breathing_hz"]
    out["T3"] = {"share": share, "hz": hz, "met": bool(abs(share - 0.37) <= 0.05 and abs(hz - 0.8) <= 0.02)}
    # T4 walking: 15 +- 3% of daytime
    walk = s["walking_share_of_day"]
    out["T4"] = {"share_of_day": walk, "met": bool(abs(walk - 0.15) <= 0.03) if cfg.maternal_day else None}
    # T5 space: s(g) non-increasing over segment starts, s(40) = 0.92
    pts = sorted((float(w), float(v)) for w, v in s["wall_scale_at_segments"])
    vals = [v for _, v in pts]
    s40 = wall_scale(40.0, cfg.p("space"))
    out["T5"] = {"first": pts[0], "last": pts[-1], "s40": s40,
                 "met": bool(all(b <= a + 1e-12 for a, b in zip(vals, vals[1:])) and abs(s40 - 0.92) < 1e-9)}
    # T6 physical contact: touch >= 50% of steps with and without the torso; within/across >= 2
    dp = c["dp_correlation"]
    out["T6"] = {"touch": c["contact_step_fraction"], "touch_without_torso": c["duty_without_torso"],
                 "dp_within": dp["within"], "dp_across": dp["across"], "dp_ratio": dp["ratio"],
                 "met": bool(c["contact_step_fraction"] >= 0.5 and c["duty_without_torso"] >= 0.5 and dp["ratio"] >= 2.0)}
    # T7 adaptation: torso output < 0.1 on >= 90% of still, non-breathing steps
    t7 = s["torso_output_below_0_1_when_still"]
    out["T7"] = {"share": t7, "steps": s["torso_still_steps"],
                 "met": bool(t7 >= 0.90) if cfg.receptor_adaptation else None}
    return out


def mean_verdicts(per_seed: dict[int, dict]) -> dict:
    """A target is met when it holds on every seed; the seed values are listed with it."""
    names = sorted({k for v in per_seed.values() for k in v})
    return {k: {"every_seed": all(v[k]["met"] for v in per_seed.values() if v[k]["met"] is not None),
                "by_seed": {s: v[k]["met"] for s, v in per_seed.items()}} for k in names}


def contact_table(m: dict) -> dict:
    out = {}
    for name in ("contacts", "receptor_contacts"):
        c = m[name]
        dp = c["dp_correlation"]
        out[name] = {"touch": c["contact_step_fraction"], "touch_without_torso": c["duty_without_torso"],
                     "region_duty": c["region_duty"], "dp_within": dp["within"], "dp_across": dp["across"],
                     "dp_ratio": dp["ratio"], "episode_median": c["episode_steps"]["median"],
                     "episode_median_by_region": {r: v["median"] for r, v in c["episode_steps"]["by_region"].items()},
                     "onsets_per_1000": c["contact_onsets_per_1000"]}
    return out


# --- L(a): the declared rule ---------------------------------------------------------------------------
def declared_L(run_dirs: list[Path]) -> dict:
    lengths, cut, by_region = [], [], {r: [] for r in REGIONS}
    for d in run_dirs:
        with np.load(d / "contact_episodes.npz") as z:
            for r in REGIONS:
                e, c = z[f"physical_{r}"], z[f"physical_{r}_censored"]
                lengths.append(e)
                cut.append(c)
                by_region[r].append(e)
    e, c = np.concatenate(lengths), np.concatenate(cut)
    p99 = float(np.percentile(e, 99))
    done = e[~c]
    return {"p99_all": p99, "L": round_up(p99), "n_episodes": int(e.size), "censored_share": float(c.mean()),
            "p99_completed_only": float(np.percentile(done, 99)) if done.size else float("nan"),
            "p99_by_region": {r: float(np.percentile(np.concatenate(v), 99)) for r, v in by_region.items()
                              if sum(x.size for x in v)}}


# --- L(b): the receptor-output rule ----------------------------------------------------------------------
def _segments(run_dir: Path) -> list[dict]:
    """Each logged segment in time order: world-step index ``t``, receptor output ``R`` (rows = steps,
    columns = channels) and the breathing and walking flags."""
    st = load_steps(run_dir)
    order = np.argsort(st["t"], kind="stable")
    seg = st["segment"][order]
    out = []
    for k in np.unique(seg):
        sel = seg == k
        out.append({"t": st["t"][order][sel].astype(np.int64),
                    "R": st["receptor_output"][order][sel].astype(np.float64),
                    "breathing": st["breathing"][order][sel].astype(bool),
                    "walking": st["walking"][order][sel].astype(bool)})
    return out


class RhythmRegression:
    """Change log 45: least-squares removal of the world's global rhythms from receptor-output
    changes. Columns: an intercept, each rhythm's on/off flag and, while it is on, the sine and cosine
    of every harmonic of its frequency below the Nyquist frequency, from the world-step index (the
    rhythms run on world time, with the same phase in every bout). Accumulates each region's share of
    change variance the rhythms explain (R^2)."""

    def __init__(self, rhythms: dict[str, float], dt: float):
        self.rhythms, self.dt = dict(rhythms), float(dt)
        self.ss_tot = np.zeros(len(REGIONS))
        self.ss_fit = np.zeros(len(REGIONS))

    def design(self, seg: dict) -> np.ndarray:
        t = seg["t"].astype(np.float64)
        cols = [np.ones(t.size)]
        for name, hz in self.rhythms.items():
            on = seg[name].astype(np.float64)
            cols.append(on)
            for h in range(1, int(math.floor(0.5 / self.dt / hz - 1e-9)) + 1):
                phase = 2.0 * np.pi * h * hz * self.dt * t
                cols += [on * np.sin(phase), on * np.cos(phase)]
        return np.column_stack(cols)

    def __call__(self, dp: np.ndarray, seg: dict, region: np.ndarray) -> np.ndarray:
        X = self.design(seg)
        beta = np.linalg.lstsq(X, dp, rcond=None)[0]
        res = dp - X @ beta
        tot = ((dp - dp.mean(axis=0)) ** 2).sum(axis=0)
        fit = np.maximum(tot - (res ** 2).sum(axis=0), 0.0)
        for r in range(len(REGIONS)):
            self.ss_tot[r] += tot[region == r].sum()
            self.ss_fit[r] += fit[region == r].sum()
        return res

    def r2(self) -> dict[str, float]:
        return {REGIONS[r]: float(self.ss_fit[r] / self.ss_tot[r]) if self.ss_tot[r] > 0 else float("nan")
                for r in range(len(REGIONS))}


def _standardize(dp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sd = dp.std(axis=0)
    ok = sd > 1e-12 * max(float(np.abs(dp).max()), 1e-300)   # contact that never changes does not count
    z = np.zeros_like(dp)
    z[:, ok] = (dp[:, ok] - dp[:, ok].mean(axis=0)) / sd[ok]
    return z, ok


def _surrogate(z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each channel with its Fourier phases randomized independently: its own spectrum (rhythms
    included) is kept, its coherence with every other channel is not (change log 45)."""
    M = z.shape[0]
    F = np.fft.rfft(z, axis=0)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=F.shape)
    phase[0] = 0.0
    if M % 2 == 0:
        phase[-1] = 0.0
    return np.fft.irfft(F * np.exp(1j * phase), n=M, axis=0)


def _moving_average(x: np.ndarray, w: int = 50) -> np.ndarray:
    k = np.ones(w)
    return np.convolve(x, k, "same") / np.convolve(np.ones_like(x), k, "same")


def receptor_L(runs: list[tuple[Path, np.ndarray]], K: int = 15000, window: int = 50, transform=None,
               seed: int = 45) -> dict:
    """Mean Pearson correlation of receptor-output changes dp_i(t), dp_j(t + k) over ordered pairs
    i != j of one region, pooled over segments and runs, and L(b) as declared in change log 43 with
    entry 44's threshold. The noise floor (entry 45) is the same statistic on phase-randomized
    surrogates of the same streams: a pairing across segments is not unrelated here, because the
    world's rhythms keep one phase in world time and an R1 segment holds a whole number of their
    periods. ``transform(dp, seg, region)`` replaces the changes first (entry 45: rhythms regressed
    out)."""
    regs = list(range(len(REGIONS)))
    num, den, nnum = {}, {r: 0 for r in regs}, {}
    excluded = total = 0
    M = None
    for run_index, (run_dir, region) in enumerate(runs):
        segs = _segments(run_dir)
        if M is None:                                    # one lag range for every run: half a segment
            M = min(len(sg["R"]) for sg in segs) - 1
            K = min(K, (M + 1) // 2)
            nfft = 1 << int(math.ceil(math.log2(2 * M)))
            norm = (M - np.arange(K + 1)).astype(float)
            num = {r: np.zeros(K + 1) for r in regs}
            nnum = {r: np.zeros(K + 1) for r in regs}
        if min(len(sg["R"]) for sg in segs) - 1 < M:
            raise ValueError(f"{run_dir}: a logged segment is shorter than the first run's")
        for s, sg in enumerate(segs):
            dp = np.diff(sg["R"][:M + 1], axis=0)
            if transform is not None:
                dp = transform(dp, {k: v[1:M + 1] for k, v in sg.items() if k != "R"}, region)
            z, ok = _standardize(dp)
            Z = np.fft.rfft(z, n=nfft, axis=0)
            S = np.fft.rfft(_surrogate(z, np.random.default_rng([seed, run_index, s])), n=nfft, axis=0)
            excluded += int((~ok).sum())
            total += ok.size
            for r in regs:
                a = np.flatnonzero((region == r) & ok)
                if a.size < 2:
                    continue
                for acc, X in ((num, Z), (nnum, S)):
                    A = X[:, a].sum(axis=1)
                    cross = np.fft.irfft(np.conj(A) * A, n=nfft)[:K + 1]
                    diag = np.fft.irfft((np.abs(X[:, a]) ** 2).sum(axis=1), n=nfft)[:K + 1]
                    acc[r] += (cross - diag) / norm
                den[r] += a.size * (a.size - 1)
    nden = den

    def settle(C: np.ndarray, Cn: np.ndarray) -> dict:
        """Change log 44: near zero = below 5% of C(0), and never below twice the noise floor."""
        ma, man = _moving_average(C, window), _moving_average(Cn, window)
        eps = float(np.max(np.abs(man)))
        thr = max(0.05 * abs(float(C[0])), 2.0 * eps)
        above = np.abs(ma) > thr
        if above[-1]:
            L = None                                     # never settles within half a segment
        else:
            last = np.flatnonzero(above)
            L = int(last[-1] + 1) if last.size else 0
        first_below = int(np.flatnonzero(~above)[0]) if (~above).any() else None
        return {"L_raw": L, "L": round_up(max(L, 1)) if L is not None else None, "settled": L is not None,
                "epsilon": eps, "threshold": thr, "first_lag_below_threshold": first_below,
                "C": {str(k): float(C[k]) for k in LAGS_SHOWN if k <= K},
                "C_smoothed": {str(k): float(ma[k]) for k in LAGS_SHOWN if k <= K}}

    pooled_num, pooled_den = sum(num[r] for r in regs), sum(den[r] for r in regs)
    pooled_nnum, pooled_nden = sum(nnum[r] for r in regs), sum(nden[r] for r in regs)
    res = {"K": K, "window": window, "receptor_segments_left_out": excluded, "receptor_segments": total,
           "pooled": settle(pooled_num / max(pooled_den, 1), pooled_nnum / max(pooled_nden, 1)),
           "pairs_pooled": int(pooled_den), "by_region": {}}
    for r in regs:
        if den[r] and nden[r]:
            res["by_region"][REGIONS[r]] = {**settle(num[r] / den[r], nnum[r] / nden[r]), "pairs": int(den[r])}
    return res


# --- report -------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--grid", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    grid_dir = Path(args.grid)
    grid = json.loads((grid_dir / "grid.json").read_text(encoding="utf-8"))
    rows = {}
    if (grid_dir / "results.jsonl").exists():
        for line in (grid_dir / "results.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            rows[(r["condition"], r["seed"])] = r
    report: dict = {"grid": str(grid_dir), "commit": grid["provenance"]["git_commit"], "runs": {}}
    full_dirs, full_regions, targets = [], [], {}
    for entry in grid["runs"]:
        d = grid_dir / entry["name"]
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        cfg = config_from_snapshot(entry)
        row = rows.get((entry["condition"], entry["seed"]), {})
        info = {"condition": entry["condition"], "seed": entry["seed"], "contacts": contact_table(m),
                "latency_median": m["anticipation"]["latency_median"], "latency_n": m["anticipation"]["latency_n"],
                "wall_s": row.get("wall_s"), "ms_per_step": (row["mean_wall_s_per_1000_steps"]
                                                             if row.get("mean_wall_s_per_1000_steps") else None),
                "physical_episode_p99": m["exposure"]["physical_episode_p99_steps"]}
        if entry["condition"] == "FULL":
            info["targets"] = targets[entry["seed"]] = schedule_targets(m, cfg)
            full_dirs.append(d)
            world = World(cfg, SeedTree(entry["seed"]).subtree("world"))
            full_regions.append((d, np.asarray(world.receptor_region)))
        report["runs"][entry["name"]] = info
    report["targets"] = mean_verdicts(targets)
    report["L_a_declared"] = declared_L(full_dirs)
    report["L_b_receptor_output"] = receptor_L(full_regions)                    # entries 43-44 ("raw")
    cfg0 = config_from_snapshot(next(e for e in grid["runs"] if e["condition"] == "FULL"))
    hz = {"breathing": float(cfg0.p("breathing.rate_hz")), "walking": float(cfg0.p("maternal.walk_hz"))}
    both = RhythmRegression(hz, cfg0.dt_ms / 1000.0)                            # entry 45
    report["L_b_rhythm_free"] = {**receptor_L(full_regions, transform=both), "rhythm_r2_by_region": both.r2()}
    breath = RhythmRegression({"breathing": hz["breathing"]}, cfg0.dt_ms / 1000.0)
    torso = receptor_L(full_regions, transform=breath)
    report["L_b_torso_breathing_free"] = {**torso["by_region"].get("torso", {}),
                                          "breathing_r2_torso": breath.r2()["torso"]}
    lat = [report["runs"][n]["latency_median"] for n in report["runs"] if report["runs"][n]["condition"] == "FULL"]
    report["latency_median_by_seed"] = lat
    if args.out:
        Path(args.out).write_text(json.dumps(to_native(report), indent=1, sort_keys=True), encoding="utf-8",
                                  newline="\n")
    return report


if __name__ == "__main__":
    rep = main()
    print(json.dumps({"targets": rep["targets"], "L_a": {k: rep["L_a_declared"][k] for k in
                      ("p99_all", "L", "p99_completed_only", "censored_share")},
                      "L_b": {k: rep["L_b_receptor_output"]["pooled"][k] for k in ("L_raw", "L", "epsilon", "threshold")},
                      "L_b_rhythm_free": {k: rep["L_b_rhythm_free"]["pooled"][k] for k in ("L_raw", "L", "threshold")},
                      "latency_median_by_seed": rep["latency_median_by_seed"]}, indent=1, default=str))
