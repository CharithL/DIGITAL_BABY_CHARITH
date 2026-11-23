"""Contact statistics before any learning run (review section 1; change log entries 17-22).

Two subcommands:

``silent``  a motor-silent body rests at several developmental ages; for each grid point and
            seed, the median wall pressure of the limb receptors in contact (rule 18) is written
            to ``<out>/silent.jsonl``.

``report``  reads a grid of world-only runs made with ``stage0_ablation.py`` (learners off; they
            never move the body) plus the silent check, tabulates the contact statistics per
            setting, and applies the declared targets and the selection rule of entry 21.

    python scripts/stage0_ablation.py --conditions FULL --seeds calibration --steps 50000 \
        --out runs/contact_fit --set '{"body_map": false, "forward_model": false, "attribution": false,
        "params": {"interventions": {"session_steps": 0}}}' --grid '{"params.contact.wall_k": [1.0, 1.5]}'
    python scripts/stage0_contact_stats.py silent --out runs/contact_fit --grid '{"params.contact.wall_k": [1.0, 1.5]}'
    python scripts/stage0_contact_stats.py report --out runs/contact_fit
"""
from __future__ import annotations

import argparse
import collections
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from charith.baby.stage0.config import load_conditions, load_config
from charith.baby.stage0.seeds import SeedTree
from charith.baby.stage0.types import REGIONS, MotorCommand
from charith.baby.stage0.world.world import World
from stage0_ablation import _merge, grid_points, parse_seeds

AGES = (0.5, 0.75, 1.0)


def silent_rest(over: dict, seed: int, progress: float, settle: int = 600) -> dict:
    cfg = load_config(overrides={"total_steps": 50000, **over})
    world = World(cfg, SeedTree(seed).subtree("world"))
    world.reset()
    world.t = int(progress * world.total_steps)
    zero = MotorCommand.zero()
    for _ in range(settle):
        world.step(zero)
    thr = world.touch_threshold
    world.touch_threshold = 0.0
    raw = world._pressures()                       # (3, 48) body order, before the threshold
    world.touch_threshold = thr
    # rule 18: a limb resting on the wall (some of its segment points indent it) must read above
    # threshold at its peak receptor (the spread gives every receptor of the segment a small tail)
    E, T = world.body.kinematics()
    A, B = world.body.segments(E, T)
    s = world.wall_pt_seg
    pts = A[s] + world.wall_pt_frac[:, None] * (B[s] - A[s])
    depth, _ = world.env.depth(pts, world.wall_pt_rad)
    peaks, reading = [], []
    for limb in range(4):
        region = 2 + limb
        if np.any(depth[(s == 2 + 2 * limb) | (s == 3 + 2 * limb)] > 0):
            peak = float(raw[0][world.skin.region == region].max())
            peaks.append(peak)
            reading.append(peak >= thr)
    return {"seed": seed, "progress": progress, "limbs_resting": len(peaks),
            "median_limb_peak_pressure": float(np.median(peaks)) if peaks else float("nan"),
            "resting_limbs_reading": float(np.mean(reading)) if reading else float("nan"),
            "wall_regions": sorted({REGIONS[r] for r in world.skin.region[raw[0] >= thr].tolist()})}


def cmd_silent(a) -> None:
    conds = load_conditions()
    seeds = [s for s, _ in parse_seeds(a.seeds, conds)]
    base = json.loads(a.set)
    jobs = []
    for label, extra in grid_points(json.loads(a.grid)):
        over = _merge(base, extra)
        for s in seeds:
            for p in AGES:
                jobs.append((label, over, s, p))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.jobs) as pool, open(out / "silent.jsonl", "w", encoding="utf-8") as fh:
        futs = [(label, pool.submit(silent_rest, over, s, p)) for label, over, s, p in jobs]
        for label, f in futs:
            fh.write(json.dumps({"grid": label, **f.result()}, sort_keys=True) + "\n")


def _mean(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def summarise(rows: list[dict]) -> dict:
    C = [r["metrics"]["contacts"] for r in rows]
    dp = [c["dp_correlation"] for c in C]
    per_seed = [{"seed": r["seed"], "duty": c["contact_step_fraction"], "duty_without_torso": c["duty_without_torso"],
                 "within": d["within"], "across": d["across"]} for r, c, d in zip(rows, C, dp)]
    return {
        "seeds": [r["seed"] for r in rows],
        "duty": _mean([c["contact_step_fraction"] for c in C]),
        "duty_without_torso": _mean([c["duty_without_torso"] for c in C]),
        "region_duty": {k: _mean([c["region_duty"][k] for c in C]) for k in REGIONS},
        "episode_mean": _mean([c["episode_steps"]["mean"] for c in C]),
        "episode_median": _mean([c["episode_steps"]["median"] for c in C]),
        "within": _mean([d["within"] for d in dp]), "across": _mean([d["across"] for d in dp]),
        "valid_receptors": _mean([d["valid_receptors"] for d in dp]),
        "wall_median": _mean([c["wall_pressure_in_contact"]["median"] for c in C]),
        "wall_saturated": _mean([c["wall_pressure_in_contact"]["saturated_share"] for c in C]),
        "twitch_touching": _mean([c["twitch_locality"]["touching_share"] for c in C]),
        "twitch_share": _mean([c["twitch_locality"]["median_share"] for c in C]),
        "onsets_per_1000": _mean([c["contact_onsets_per_1000"] for c in C]),
        "receptors_ever_touched": _mean([c["receptors_ever_touched"] for c in C]),
        "per_seed": per_seed,
    }


def targets(s: dict) -> dict:
    def b_ok(w, x):
        return bool(np.isfinite(w) and np.isfinite(x) and w >= 2.0 * x)
    ok_a = all(p["duty"] >= 0.5 for p in s["per_seed"]) and s["duty"] >= 0.5
    ok_a2 = all(p["duty_without_torso"] >= 0.5 for p in s["per_seed"]) and s["duty_without_torso"] >= 0.5
    ok_b = all(b_ok(p["within"], p["across"]) for p in s["per_seed"]) and b_ok(s["within"], s["across"])
    return {"a_duty": ok_a, "a_without_torso": ok_a2, "b_correlation": ok_b,
            "graded": bool(np.isfinite(s["wall_saturated"]) and s["wall_saturated"] <= 0.2)}


def cmd_report(a) -> None:
    out = Path(a.out)
    rows = [json.loads(l) for l in open(out / "results.jsonl", encoding="utf-8")]
    grid = json.loads((out / "grid.json").read_text(encoding="utf-8"))
    meta = {e["name"]: e for e in grid["runs"]}
    groups = collections.defaultdict(list)
    contact = {}
    for r in rows:
        c = meta[Path(r["run_dir"]).name]["config"]
        key = (r["condition"], c["environment"], c["contact_model"], r["grid"])
        groups[key].append(r)
        contact[key] = c["params"]["contact"]
    silent = collections.defaultdict(list)
    sp = out / "silent.jsonl"
    if sp.exists():
        for l in open(sp, encoding="utf-8"):
            x = json.loads(l)
            silent[x["grid"]].append(x)
    report = []
    for (cond, env, model, label), rs in sorted(groups.items()):
        s = summarise(sorted(rs, key=lambda r: r["seed"]))
        t = targets(s)
        sil = silent.get(label, [])
        resting = [x for x in sil if x["limbs_resting"] > 0]
        t["rule18_resting"] = bool(resting) and all(x["median_limb_peak_pressure"] >= 0.05 for x in resting)
        report.append({"condition": cond, "environment": env, "contact_model": model, "grid": label,
                       "summary": s, "targets": t,
                       "cramp_end": float(contact[(cond, env, model, label)]["cramp"][1]),
                       "wall_k": float(contact[(cond, env, model, label)]["wall_k"]),
                       "silent_median_at_age": {str(p): _mean([x["median_limb_peak_pressure"] for x in sil if x["progress"] == p])
                                                for p in AGES} if sil else {},
                       "silent_limbs_resting_at_age": {str(p): _mean([x["limbs_resting"] for x in sil if x["progress"] == p])
                                                       for p in AGES} if sil else {}})
    (out / "contact_report.json").write_text(json.dumps(report, indent=1, sort_keys=True), encoding="utf-8")
    print("| Condition | Model | Setting | Touch % (without torso) | Head / torso / arms / legs % | "
          "dp corr within / across | Episode mean / median | Wall pressure median (saturated %) | "
          "Twitches touching % / share on moving limb | Resting limb pressure at 40 wk | Targets a, a w/o torso, b, graded, rule 18 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for x in report:
        s, t = x["summary"], x["targets"]
        rd = s["region_duty"]
        arms = 50 * (rd["left_arm"] + rd["right_arm"])
        legs = 50 * (rd["left_leg"] + rd["right_leg"])
        rest = x["silent_median_at_age"].get("1.0", float("nan"))
        flags = ", ".join("y" if t[k] else "n" for k in ("a_duty", "a_without_torso", "b_correlation", "graded", "rule18_resting"))
        print(f"| {x['condition']} | {x['contact_model']} | {x['grid'] or '-'} | {100 * s['duty']:.1f} ({100 * s['duty_without_torso']:.1f}) | "
              f"{100 * rd['head']:.1f} / {100 * rd['torso']:.1f} / {arms:.1f} / {legs:.1f} | {s['within']:.3f} / {s['across']:.3f} | "
              f"{s['episode_mean']:.0f} / {s['episode_median']:.0f} | {s['wall_median']:.2f} ({100 * s['wall_saturated']:.1f}) | "
              f"{100 * s['twitch_touching']:.0f} / {s['twitch_share']:.2f} | {rest:.2f} | {flags} |")
    if a.select:
        ok = [x for x in report if x["environment"] == "womb" and x["contact_model"] == "continuous"
              and all(x["targets"][k] for k in ("a_duty", "a_without_torso", "b_correlation", "graded", "rule18_resting"))]
        ok.sort(key=lambda x: (-x["cramp_end"], -x["wall_k"]))   # loosest wall, then stiffest
        print("\nsettings meeting every requirement:", [x["grid"] for x in ok])
        print("selected (loosest wall, then stiffest):", ok[0]["grid"] if ok else None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("silent")
    s.add_argument("--out", required=True)
    s.add_argument("--seeds", default="calibration")
    s.add_argument("--grid", default="{}")
    s.add_argument("--set", default="{}")
    s.add_argument("--jobs", type=int, default=20)
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    r.add_argument("--select", action="store_true", help="apply the selection rule of change log entry 21")
    a = ap.parse_args()
    cmd_silent(a) if a.cmd == "silent" else cmd_report(a)


if __name__ == "__main__":
    main()
