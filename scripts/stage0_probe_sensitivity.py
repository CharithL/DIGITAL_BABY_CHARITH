"""POST-HOC sensitivity analysis of the S3 probe (not a declared pass rule; change log 32).

The declared probe (change log 26) presses each body region with that region's own median
pressure and patch size. Where regions differ a lot in typical touch (the pressed back, binary
rigid contact, a mattress) the stimulus strength then differs by region, and strength alone can
make units look selective: the shuffled-label null keeps the per-region strengths, so it rises.
This script re-scores the saved final maps (``final_maps.npz``, the touch map and the waves-only
map) with one run-wide pressure and patch size (the run's pooled medians) for every region, with
the same response width rule and a 100-shuffle null. It reads only saved files; nothing is rerun.

    python scripts/stage0_probe_sensitivity.py --out runs/s35r
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from charith.baby.stage0.evaluator.metrics import beats_control, selectivity, single_part_fraction
from charith.baby.stage0.evaluator.probes import _region_touches

CONDITIONS = ["FULL", "no_touch_protomap", "contact_collision", "env_womb_rigid", "env_bed", "env_bed_g25",
              "env_open", "no_twitches", "no_weak_early_muscle"]
PAIRS = [("FULL", "env_bed"), ("FULL", "env_bed_g25"), ("FULL", "env_open"), ("FULL", "env_womb_rigid"),
         ("FULL", "contact_collision"), ("FULL", "no_touch_protomap")]


def probe(w, mean, var, region, pos, k, pressure, rng, shuffles=100, sigma_scale=0.5, threshold=0.5):
    """The declared probe's scoring on a split touch map, with one patch size and pressure."""
    scale = 1.0 / np.sqrt(48.0)
    sd = np.sqrt(max(float(np.mean(var)), 1e-6))

    def dist(T):
        X = np.clip((T - mean) / sd, -8.0, 8.0) * scale
        return np.sum(X ** 2, 1)[:, None] + np.sum(w ** 2, 1)[None, :] - 2.0 * X @ w.T

    t, lab = _region_touches(region, pos, rng, 10, k, pressure, mean)
    d = dist(t)
    s2 = sigma_scale * float(np.median(d))
    si, _ = selectivity(np.exp(-d / s2), lab)
    frac = single_part_fraction(si, threshold)
    null = []
    for _ in range(shuffles):
        sh = rng.permutation(region)
        ts, ls = _region_touches(sh, pos, rng, 10, k, pressure, mean)
        si_s, _ = selectivity(np.exp(-dist(ts) / s2), ls)
        null.append(single_part_fraction(si_s, threshold))
    return frac, float(np.quantile(null, 0.95))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.out)
    rows = [json.loads(l) for l in open(root / "results.jsonl", encoding="utf-8")]
    by = defaultdict(dict)
    for r in rows:
        by[r["condition"]][r["seed"]] = r
    res = {}
    print("| Condition | Patch / pressure (run-wide) | Single-part fraction, seeds | Null 95th pct., seeds | Beats null | Waves-only, seeds | Final beats waves-only |")
    print("|---|---|---|---|---|---|---|")
    for c in CONDITIONS:
        if c not in by:
            continue
        out = []
        for s in sorted(by[c]):
            pm = by[c][s]["metrics"]["contacts"]["probe_match"]
            k, p = float(pm["patch_all"]), float(pm["pressure_all"])
            z = np.load(root / f"{c}_seed{s}" / "final_maps.npz")
            f, n95 = probe(z["body_map_w"], z["touch_mean"], z["touch_var"], z["receptor_region"],
                           z["receptor_positions"], k, p, np.random.default_rng(1000 + s))
            wf = float("nan")
            if "wave_body_map_w" in z.files:
                wf, _ = probe(z["wave_body_map_w"], z["wave_touch_mean"], z["wave_touch_var"], z["receptor_region"],
                              z["receptor_positions"], k, p, np.random.default_rng(2000 + s))
            out.append((f, n95, wf, k, p))
        res[c] = out
        A = np.array([o[:3] for o in out])
        rn = beats_control(A[:, 0], A[:, 1])
        wave = "— | —"
        if np.isfinite(A[:, 2]).all():
            rw = beats_control(A[:, 0], A[:, 2])
            wave = f"{', '.join(f'{x:.3f}' for x in A[:, 2])} | {rw['wins']}/5 ({'pass' if rw['pass'] else 'fail'})"
        print(f"| {c} | {out[0][3]:.0f} / {out[0][4]:.3f} | {', '.join(f'{x:.3f}' for x in A[:, 0])} | "
              f"{', '.join(f'{x:.3f}' for x in A[:, 1])} | {rn['wins']}/5 (mean {rn['mean']:.3f} vs {rn['control_mean']:.3f}; "
              f"{'pass' if rn['pass'] else 'fail'}) | {wave} |")
    print("\n| Margin comparison (run-wide probe) | A wins | Mean margin A | Mean margin B | A beats B |")
    print("|---|---|---|---|---|")
    for x, y in PAIRS:
        if x in res and y in res:
            r = beats_control([o[0] - o[1] for o in res[x]], [o[0] - o[1] for o in res[y]])
            print(f"| {x} vs {y} | {r['wins']}/5 | {r['mean']:+.3f} | {r['control_mean']:+.3f} | {'yes' if r['pass'] else 'no'} |")


if __name__ == "__main__":
    main()
