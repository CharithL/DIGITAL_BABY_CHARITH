"""Tables for the held-out re-run after the review (docs/results/stage0_s35.md, Part 3).

Applies the declared pass rules (change log 26 and 29) to a ``stage0_ablation.py`` grid:

* S3: the touch map's single-part fraction beats the shuffled-label null in >= 4 of 5 seeds and
  on the mean; with ``touch_protomap`` on it must also beat the waves-only map.
* S4: the touch-only gain at self-generated contact onsets (horizon 1) is positive in >= 4 of 5
  seeds and on the mean; proprio gain reported separately.
* S5: motor-evidence AUC overall and per intervention type, ECE at the stated base rate.
* Orienting: the gap survives ``efference_copy=False`` if its mean there is positive and at
  least half of FULL's; then the check is marked failed.

    python scripts/stage0_s35r_report.py --out runs/s35r
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from charith.baby.stage0.evaluator.metrics import beats_control


def get(row, path, default=float("nan")):
    node = row
    for part in path.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return default
    return node


def f3(v, d=3):
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"


def mean(vals):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(v)) if v else float("nan")


def rule(values, controls):
    """>= 4 of 5 paired seeds and on the mean (Appendix B)."""
    ok = [(a, b) for a, b in zip(values, controls) if np.isfinite(a) and np.isfinite(b)]
    if not ok:
        return {"wins": 0, "n": 0, "pass": False, "mean": float("nan"), "control_mean": float("nan")}
    return beats_control([a for a, _ in ok], [b for _, b in ok])


S3_CONDITIONS = ["FULL", "no_touch_protomap", "body_map_joint", "contact_collision", "env_womb_rigid",
                 "env_bed", "env_bed_g25", "env_open", "no_twitches", "no_weak_early_muscle",
                 "pairing_shuffle_joint"]
PAIRS = [("womb vs bed (gravity 4.0)", "FULL", "env_bed"),
         ("womb vs bed (gravity 2.5)", "FULL", "env_bed_g25"),
         ("womb vs open", "FULL", "env_open"),
         ("soft womb vs rigid womb", "FULL", "env_womb_rigid"),
         ("continuous contact vs collision (S1 world)", "FULL", "contact_collision"),
         ("protomap on vs off", "FULL", "no_touch_protomap"),
         ("split maps vs joint map", "FULL", "body_map_joint"),
         ("twitches vs matched continuous movement", "FULL", "no_twitches"),
         ("weak early muscle vs strong", "FULL", "no_weak_early_muscle"),
         ("touch-position pairing vs shuffled (joint map)", "body_map_joint", "pairing_shuffle_joint")]
S5_CONDITIONS = ["FULL", "no_efference_copy", "efference_shuffle", "no_proprio"]
TYPES = ["passive_movement", "delayed_feedback", "omitted_contact", "external_touch", "mixed"]


def main() -> None:
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(Path(a.out) / "results.jsonl", encoding="utf-8")]
    grid = json.loads((Path(a.out) / "grid.json").read_text(encoding="utf-8"))
    by = defaultdict(dict)
    for r in rows:
        by[r["condition"]][r["seed"]] = r
    seeds = sorted({r["seed"] for r in rows})
    prov = grid["provenance"]
    print(f"Grid `{a.out}`: {len(rows)} runs, seeds {seeds}, commit `{prov['git_commit'][:7]}`, "
          f"dirty {prov['git_dirty']}, numpy {prov['stack']['numpy']}.\n")

    S = lambda c, p: [get(by[c][s], p) for s in seeds if s in by[c]]

    print("#### S3: touch map (or joint map) selectivity\n")
    print("| Condition | Single-part fraction, seeds | Null 95th pct. (mean) | Beats null | Waves-only map | Beats waves-only | Units winning on touch steps (≥ 1%) | S3 pass |")
    print("|---|---|---|---|---|---|---|---|")
    s3 = {}
    for c in S3_CONDITIONS:
        if c not in by:
            continue
        spf = S(c, "metrics.final.body_map.single_part_fraction")
        null = S(c, "metrics.final.body_map.null_p95")
        wave = S(c, "metrics.final.wave_phase.body_map.single_part_fraction")
        r_null = rule(spf, null)
        has_wave = any(np.isfinite(w) for w in wave)
        r_wave = rule(spf, wave) if has_wave else None
        ok = r_null["pass"] and (r_wave is None or r_wave["pass"])
        s3[c] = {"null": r_null, "wave": r_wave, "pass": ok}
        units = S(c, "metrics.final.touch_learning.units_winning")
        units1 = S(c, "metrics.final.touch_learning.units_winning_1pct")
        print(f"| {c} | {', '.join(f3(x) for x in spf)} | {f3(mean(null))} | {r_null['wins']}/{r_null['n']} "
              f"(mean {f3(r_null['mean'])} vs {f3(r_null['control_mean'])}) | "
              + (f"{', '.join(f3(x) for x in wave)} | {r_wave['wins']}/{r_wave['n']} (mean {f3(r_wave['mean'])} vs {f3(r_wave['control_mean'])}) | "
                 if r_wave else "— | — | ")
              + f"{f3(mean(units), 1)} ({f3(mean(units1), 1)}) | {'**pass**' if ok else 'fail'} |")
    if "body_map_joint" in by:
        spf = S("body_map_joint", "metrics.final.body_map_touch_only.single_part_fraction")
        null = S("body_map_joint", "metrics.final.body_map_touch_only.null_p95")
        r = rule(spf, null)
        print(f"\nJoint map scored on its touch weights alone: {', '.join(f3(x) for x in spf)}; null 95th pct. mean "
              f"{f3(mean(null))}; beats null {r['wins']}/{r['n']}.")

    print("\n#### Paired comparisons\n")
    print("Each run's probe is matched to its own contact statistics, so its null differs between "
          "environments; the comparable quantity is the margin over the run's own null (single-part "
          "fraction minus null 95th percentile). Raw fractions are shown for completeness.\n")
    print("| Comparison | Margin: A wins (paired seeds) | Mean margin A | Mean margin B | A beats B on margin | Raw: A wins | Raw means A / B |")
    print("|---|---|---|---|---|---|---|")
    marg = lambda c: [x - y for x, y in zip(S(c, "metrics.final.body_map.single_part_fraction"),
                                             S(c, "metrics.final.body_map.null_p95"))]
    for label, x, y in PAIRS:
        if x in by and y in by:
            rm = rule(marg(x), marg(y))
            rr = rule(S(x, "metrics.final.body_map.single_part_fraction"), S(y, "metrics.final.body_map.single_part_fraction"))
            print(f"| {label} | {rm['wins']}/{rm['n']} | {rm['mean']:+.3f} | {rm['control_mean']:+.3f} | {'yes' if rm['pass'] else 'no'} | "
                  f"{rr['wins']}/{rr['n']} | {f3(rr['mean'])} / {f3(rr['control_mean'])} |")

    print("\n#### Contact statistics (held-out runs)\n")
    print("| Condition | Touch % (without torso) | dp corr within / across | Episode mean / median | Twitches touching % / share on moving limb |")
    print("|---|---|---|---|---|")
    for c in S3_CONDITIONS:
        if c not in by:
            continue
        print(f"| {c} | {f3(100 * mean(S(c, 'metrics.contacts.contact_step_fraction')), 1)} "
              f"({f3(100 * mean(S(c, 'metrics.contacts.duty_without_torso')), 1)}) | "
              f"{f3(mean(S(c, 'metrics.contacts.dp_correlation.within')))} / {f3(mean(S(c, 'metrics.contacts.dp_correlation.across')))} | "
              f"{f3(mean(S(c, 'metrics.contacts.episode_steps.mean')), 0)} / {f3(mean(S(c, 'metrics.contacts.episode_steps.median')), 0)} | "
              f"{f3(100 * mean(S(c, 'metrics.contacts.twitch_locality.touching_share')), 0)} / {f3(mean(S(c, 'metrics.contacts.twitch_locality.median_share')), 2)} |")

    print("\n#### S4: action model vs twin (gain = (twin - action) / twin)\n")
    print("| Condition | Self-generated onsets (drift-only) | Touch gain h1 / h3 / h10 | Touch gain > 0 (seeds) | Proprio gain h1 / h3 / h10 | All-steps touch / proprio gain h1 | S4 bar (touch, h1) |")
    print("|---|---|---|---|---|---|---|")
    for c in ["FULL"] + [x for x in S5_CONDITIONS[1:]] + ["contact_collision", "env_bed", "no_touch_protomap"]:
        if c not in by:
            continue
        tg = {d: S(c, f"metrics.forward_model.gain.self_onset_touch_h{d}") for d in (1, 3, 10)}
        pg = {d: S(c, f"metrics.forward_model.gain.self_onset_proprio_h{d}") for d in (1, 3, 10)}
        r = rule(tg[1], [0.0] * len(tg[1]))
        print(f"| {c} | {f3(mean(S(c, 'metrics.forward_model.n_self_generated_onsets')), 0)} "
              f"({f3(mean(S(c, 'metrics.forward_model.n_drift_onsets')), 0)}) | "
              + " / ".join(f3(mean(tg[d])) for d in (1, 3, 10)) + f" | {r['wins']}/{r['n']} | "
              + " / ".join(f3(mean(pg[d])) for d in (1, 3, 10)) + " | "
              f"{f3(mean(S(c, 'metrics.forward_model.gain.all_touch_h1')))} / {f3(mean(S(c, 'metrics.forward_model.gain.all_proprio_h1')))} | "
              f"{'**pass**' if r['pass'] else 'fail'} |")

    print("\n#### S5: motor-evidence AUC (self vs external), balanced events\n")
    print("| Condition | AUC overall, seeds | Mean | " + " | ".join(TYPES) + " | ECE (base rate) | Balanced events per class |")
    print("|---|---|---|" + "---|" * len(TYPES) + "---|---|")
    for c in S5_CONDITIONS:
        if c not in by:
            continue
        auc = S(c, "metrics.attribution.auc_all")
        print(f"| {c} | {', '.join(f3(x) for x in auc)} | {f3(mean(auc))} | "
              + " | ".join(f3(mean(S(c, f'metrics.attribution.auc_by_type.{t}'))) for t in TYPES)
              + f" | {f3(mean(S(c, 'metrics.attribution.ece_p_self')))} ({f3(mean(S(c, 'metrics.attribution.ece_base_rate')), 2)}) | "
              f"{f3(mean(S(c, 'metrics.attribution.n_balanced')), 0)} |")
    if "FULL" in by:
        c = "FULL"
        print(f"\nTouch match in FULL sessions: self-touch {f3(mean(S(c, 'metrics.attribution.self_touch_patch')), 2)} receptors at "
              f"{f3(mean(S(c, 'metrics.attribution.self_touch_pressure')), 3)}; external touch "
              f"{f3(mean(S(c, 'metrics.attribution.ext_touch_patch')), 2)} receptors at {f3(mean(S(c, 'metrics.attribution.ext_touch_pressure')), 3)}. "
              f"Unbalanced base rate {f3(mean(S(c, 'metrics.attribution.unbalanced_base_rate')), 3)}.")
        print("\nEvents per session (FULL, mean): " + ", ".join(
            f"{k} {f3(mean(S(c, f'metrics.attribution.n_events.{k}')), 0)}" for k in
            ["self_contact", "own_movement", "external_touch", "passive_movement", "mixed", "delayed_feedback", "omitted_contact"]))

    print("\n#### Orienting readout (wake-like cheek touch)\n")
    print("| Condition | Self cheek | External cheek | Gap (external - self) |")
    print("|---|---|---|---|")
    gaps = {}
    for c in ["FULL", "no_efference_copy", "efference_shuffle", "no_proprio"]:
        if c not in by:
            continue
        s_, e_ = mean(S(c, "metrics.attribution.orient_self_cheek")), mean(S(c, "metrics.attribution.orient_external_cheek"))
        gaps[c] = e_ - s_
        print(f"| {c} | {f3(s_)} | {f3(e_)} | {f3(gaps[c])} |")
    if "FULL" in gaps and "no_efference_copy" in gaps:
        g_full, g_off = gaps["FULL"], gaps["no_efference_copy"]
        # guide S5: "the orienting difference, if any, disappears with efference_copy=False"; a
        # difference of either sign that keeps its sign and at least half its size has not
        # disappeared (change log 32: the declared wording covered only a positive gap)
        survives = bool(np.sign(g_off) == np.sign(g_full) and abs(g_off) >= 0.5 * abs(g_full))
        expected = g_full > 0
        print(f"\nOrienting check: FULL gap {f3(g_full)} ({'external above self, as expected' if expected else 'external below self'}); "
              f"with `efference_copy=False` {f3(g_off)}. The difference {'persists' if survives else 'disappears'} without the "
              f"efference copy -> **{'failed' if (survives or not expected) else 'passed'}**.")

    print("\n#### Runtime\n")
    print("| Condition | Wall s per 1,000 steps | Wall s per run |")
    print("|---|---|---|")
    for c in sorted(by):
        print(f"| {c} | {f3(mean(S(c, 'mean_wall_s_per_1000_steps')), 2)} | {f3(mean(S(c, 'wall_s')), 0)} |")


if __name__ == "__main__":
    main()
