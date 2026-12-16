"""Revision 2, step 6 (change log 38, 39, 55): read the held-out grid and apply entry 38's rules.

* S3: FULL's touch map beats its shuffled-label null 95th percentile in >= 16 of 20 seeds and
  on the mean (mean single-part fraction above the mean null 95th percentile).
* The womb's contribution: FULL vs ``waves_only``, paired by seed. Mean difference in single-part
  fraction with a 95% t-interval, a two-sided paired t-test and an exact Wilcoxon signed-rank test.
  Shown if the CI's lower bound is > 0 and the mean >= 0.05; none that matters if the CI lies
  within +-0.05; otherwise inconclusive. The other conditions are compared with FULL the same way.
* Per-region selectivity: single-part units preferring each region, per condition (the per-region
  shuffled-label null is not saved by the probe, so only the counts are reported).
* Anticipation (horizon 3 primary; 1 and 10 reported): the index by age bin; a per-seed slope
  across the four bins, with the mean slope tested by a one-sample t-test over seeds; and the
  action index minus the twin's index, per seed (mean over bins), tested the same way.
* Learning curves: the single-part fraction at each weekly probe, mean over seeds.

    python scripts/stage0_r2_heldout.py --grid runs/r2_heldout_R0 --out runs/r2_heldout_R0/heldout.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

import _bootstrap  # noqa: F401

DIFF = 0.05          # smallest difference that matters (entry 38)
from charith.baby.stage0.types import REGIONS  # noqa: E402


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    """a - b, paired by seed."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = d.size
    m, sd = float(d.mean()), float(d.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)) if n > 1 else float("nan")
    lo, hi = m - half, m + half
    t = stats.ttest_rel(a, b)
    nz = d[d != 0]
    w = stats.wilcoxon(nz, method="exact") if nz.size else None
    if lo > 0 and m >= DIFF:
        verdict = "shown"
    elif lo >= -DIFF and hi <= DIFF:
        verdict = "none that matters"
    else:
        verdict = "inconclusive"
    return {"n": n, "mean_diff": m, "ci95": [lo, hi], "t_p": float(t.pvalue),
            "wilcoxon_p": float(w.pvalue) if w is not None else float("nan"), "verdict": verdict}


def one_sample(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return {"n": int(x.size), "mean": float(x.mean()) if x.size else float("nan"), "p_one_sided": float("nan")}
    t = stats.ttest_1samp(x, 0.0, alternative="greater")
    return {"n": int(x.size), "mean": float(x.mean()), "sd": float(x.std(ddof=1)), "p_one_sided": float(t.pvalue)}


def anticipation(m: dict, h: str) -> dict:
    bins = m["anticipation"]["by_horizon"].get(h, [])
    act = [b["action_index"] if b.get("events") and b.get("controls") else float("nan") for b in bins]
    twin = [b["twin_index"] if b.get("events") and b.get("controls") else float("nan") for b in bins]
    x = np.arange(len(act), dtype=float)
    ok = np.isfinite(act)
    slope = float(np.polyfit(x[ok], np.asarray(act)[ok], 1)[0]) if ok.sum() >= 2 else float("nan")
    gap = float(np.nanmean(np.asarray(act) - np.asarray(twin))) if len(act) else float("nan")
    return {"action": act, "twin": twin, "slope": slope, "action_minus_twin": gap,
            "events": [b.get("events", 0) for b in bins]}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--grid", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    gdir = Path(args.grid)
    grid = json.loads((gdir / "grid.json").read_text(encoding="utf-8"))
    runs: dict = {}
    for e in grid["runs"]:
        f = gdir / e["name"] / "metrics.json"
        if not f.exists():
            continue
        runs.setdefault(e["condition"], {})[e["seed"]] = json.loads(f.read_text(encoding="utf-8"))
    rep: dict = {"grid": str(gdir), "commit": grid["provenance"]["git_commit"],
                 "runs_found": {c: len(v) for c, v in runs.items()}, "conditions": {}}
    full = runs.get("FULL", {})
    for cond, by_seed in runs.items():
        seeds = sorted(by_seed)
        sp = np.array([by_seed[s]["final"]["body_map"]["single_part_fraction"] for s in seeds])
        nl = np.array([by_seed[s]["final"]["body_map"]["null_p95"] for s in seeds])
        spr = np.array([by_seed[s]["final"]["body_map_per_region"]["single_part_fraction"] for s in seeds])
        nlr = np.array([by_seed[s]["final"]["body_map_per_region"]["null_p95"] for s in seeds])
        sel = np.array([by_seed[s]["final"]["body_map"]["selective_units_by_region"] for s in seeds])
        curve = np.array([[p["body_map"]["single_part_fraction"] for p in by_seed[s]["probes"]] for s in seeds])
        cnull = np.array([[p["body_map"]["null_p95"] for p in by_seed[s]["probes"]] for s in seeds])
        c = {"seeds": seeds, "single_part": sp.tolist(), "null_p95": nl.tolist(),
             "beats_null_seeds": int((sp > nl).sum()), "mean_single_part": float(sp.mean()),
             "mean_null_p95": float(nl.mean()),
             "S3_pass": bool((sp > nl).sum() >= math.ceil(0.8 * len(seeds)) and sp.mean() > nl.mean()),
             "per_region_probe": {"beats_null_seeds": int((spr > nlr).sum()), "mean_single_part": float(spr.mean()),
                                  "mean_null_p95": float(nlr.mean())},
             "selective_units_by_region_mean": dict(zip(REGIONS, sel.mean(0).round(3).tolist())),
             "curve_mean": curve.mean(0).round(4).tolist(), "curve_null_mean": cnull.mean(0).round(4).tolist(),
             "curve_beats_null_seeds": (curve > cnull).sum(0).tolist()}
        ant = {}
        for h in ("3", "1", "10"):
            per = [anticipation(by_seed[s], h) for s in seeds]
            ant[h] = {"index_by_bin_mean": np.nanmean(np.array([p["action"] for p in per], float), axis=0).round(4).tolist(),
                      "slope": one_sample([p["slope"] for p in per]),
                      "action_minus_twin": one_sample([p["action_minus_twin"] for p in per]),
                      "events_per_bin_mean": np.mean(np.array([p["events"] for p in per], float), axis=0).round(1).tolist()}
        c["anticipation"] = ant
        if cond != "FULL" and full:
            common = sorted(set(seeds) & set(full))
            a = np.array([full[s]["final"]["body_map"]["single_part_fraction"] for s in common])
            b = np.array([by_seed[s]["final"]["body_map"]["single_part_fraction"] for s in common])
            c["FULL_minus_this"] = paired(a, b)
        rep["conditions"][cond] = c
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    return rep


if __name__ == "__main__":
    r = main()
    for cond, c in r["conditions"].items():
        print(f"{cond}: S3 {'pass' if c['S3_pass'] else 'fail'} ({c['beats_null_seeds']}/{len(c['seeds'])} seeds; "
              f"mean {c['mean_single_part']:.3f} vs null {c['mean_null_p95']:.3f})"
              + (f"; FULL - this {c['FULL_minus_this']['mean_diff']:+.3f} "
                 f"CI [{c['FULL_minus_this']['ci95'][0]:+.3f}, {c['FULL_minus_this']['ci95'][1]:+.3f}] "
                 f"t p={c['FULL_minus_this']['t_p']:.3g} W p={c['FULL_minus_this']['wilcoxon_p']:.3g}: "
                 f"{c['FULL_minus_this']['verdict']}" if "FULL_minus_this" in c else ""))
        a = c["anticipation"]["3"]
        print(f"   anticipation h3 by bin {a['index_by_bin_mean']}, slope {a['slope']['mean']:+.3f} "
              f"(p={a['slope']['p_one_sided']:.3g}), action-twin {a['action_minus_twin']['mean']:+.4f} "
              f"(p={a['action_minus_twin']['p_one_sided']:.3g})")
