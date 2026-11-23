"""Build Stage 0 result reports (markdown) from ablation JSONL files.

    python scripts/stage0_report.py s35 --results runs/s35/results.jsonl --out docs/results/stage0_s35.md
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401  (threads + path)
from charith.baby.stage0.evaluator.metrics import beats_control
from charith.baby.stage0.types import REGIONS


def load_rows(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def by_condition(rows: list[dict]) -> dict[str, dict[int, dict]]:
    out: dict[str, dict[int, dict]] = defaultdict(dict)
    for r in rows:
        out[r["condition"]][r["seed"]] = r
    return out


def get(row: dict, path: str, default=float("nan")):
    node = row
    for part in path.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return default
    return node


def fmt(values, digits: int = 3) -> str:
    v = np.array([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if v.size == 0:
        return "n/a"
    return f"{v.mean():.{digits}f} ± {v.std():.{digits}f}" if v.size > 1 else f"{v[0]:.{digits}f}"


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parents[1]).stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def paired(conds: dict, a: str, b: str, path: str) -> dict | None:
    if a not in conds or b not in conds:
        return None
    seeds = sorted(set(conds[a]) & set(conds[b]))
    va = [get(conds[a][s], path) for s in seeds]
    vb = [get(conds[b][s], path) for s in seeds]
    res = beats_control(va, vb)
    res["diff_mean"] = float(np.mean(np.array(va) - np.array(vb)))
    return res


def body_map_table(conds: dict, names: list[str]) -> list[str]:
    lines = ["| Condition | Single-part fraction | Null mean | Null p95 | Beats null (seeds) | Mean SI | Selective units by region (sum over seeds) |",
             "|---|---|---|---|---|---|---|"]
    for c in names:
        if c not in conds:
            continue
        rs = [conds[c][s] for s in sorted(conds[c])]
        frac = [get(r, "metrics.final.body_map.single_part_fraction") for r in rs]
        units = np.sum([get(r, "metrics.final.body_map.selective_units_by_region", [0] * 6) for r in rs], axis=0)
        beats = sum(bool(get(r, "metrics.final.body_map.beats_null", False)) for r in rs)
        lines.append(f"| {c} | {fmt(frac)} | {fmt([get(r, 'metrics.final.body_map.null_mean') for r in rs])} | "
                     f"{fmt([get(r, 'metrics.final.body_map.null_p95') for r in rs])} | {beats}/{len(rs)} | "
                     f"{fmt([get(r, 'metrics.final.body_map.mean_si') for r in rs])} | "
                     + ", ".join(f"{REGIONS[i]} {int(units[i])}" for i in range(6)) + " |")
    return lines


def contact_table(conds: dict, names: list[str]) -> list[str]:
    lines = ["| Condition | Onsets /1k | Contact-step fraction | Distinct sets /1k | Distinct sets total | Within-region co-activation | Wall onsets /1k | Self onsets /1k | Onsets /1k by region (head, torso, L arm, R arm, L leg, R leg) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for c in names:
        if c not in conds:
            continue
        rs = [conds[c][s] for s in sorted(conds[c])]
        regions = np.mean([[get(r, f"metrics.contacts.onsets_per_1000_by_region.{g}") for g in REGIONS] for r in rs], axis=0)
        lines.append(f"| {c} | {fmt([get(r, 'metrics.contacts.contact_onsets_per_1000') for r in rs], 1)} | "
                     f"{fmt([get(r, 'metrics.contacts.contact_step_fraction') for r in rs])} | "
                     f"{fmt([get(r, 'metrics.contacts.distinct_sets_per_1000') for r in rs], 1)} | "
                     f"{fmt([get(r, 'metrics.contacts.distinct_sets_total') for r in rs], 0)} | "
                     f"{fmt([get(r, 'metrics.contacts.within_region_coactivation') for r in rs])} | "
                     f"{fmt([get(r, 'metrics.contacts.onsets_per_1000_by_source.wall') for r in rs], 1)} | "
                     f"{fmt([get(r, 'metrics.contacts.onsets_per_1000_by_source.self') for r in rs], 1)} | "
                     + ", ".join(f"{v:.1f}" for v in regions) + " |")
    return lines


def runtime_table(conds: dict, names: list[str]) -> list[str]:
    lines = ["| Condition | Steps | Wall s per 1,000 steps | Wall s per run |", "|---|---|---|---|"]
    for c in names:
        if c not in conds:
            continue
        rs = [conds[c][s] for s in sorted(conds[c])]
        lines.append(f"| {c} | {rs[0]['steps']} | {fmt([r['mean_wall_s_per_1000_steps'] for r in rs], 2)} | "
                     f"{fmt([r['wall_s'] for r in rs], 1)} |")
    return lines


def curve_table(conds: dict, names: list[str]) -> list[str]:
    first = next((conds[c] for c in names if c in conds), None)
    if not first:
        return []
    probes = get(next(iter(first.values())), "metrics.probes", [])
    if not probes:
        return []
    ts = [p["t"] for p in probes]
    lines = ["| Condition | " + " | ".join(f"t={t + 1}" for t in ts) + " |", "|---|" + "---|" * len(ts)]
    for c in names:
        if c not in conds:
            continue
        vals = np.array([[p["body_map"]["single_part_fraction"] for p in get(conds[c][s], "metrics.probes", [])]
                         for s in sorted(conds[c])], float)
        if vals.ndim == 2 and vals.shape[1] == len(ts):
            lines.append(f"| {c} | " + " | ".join(f"{v:.3f}" for v in vals.mean(axis=0)) + " |")
    return lines


def comparison_lines(conds: dict, pairs: list[tuple[str, str, str]], path: str) -> list[str]:
    lines = ["| Comparison | Wins (paired seeds) | Mean A | Mean B | Mean A - B | A beats B (4 of 5 and mean) |",
             "|---|---|---|---|---|---|"]
    for label, a, b in pairs:
        res = paired(conds, a, b, path)
        if res is None:
            continue
        lines.append(f"| {label} | {res['wins']}/{res['n']} | {res['mean']:.3f} | {res['control_mean']:.3f} | "
                     f"{res['diff_mean']:+.3f} | {'yes' if res['pass'] else 'no'} |")
    return lines


S35_CONDITIONS = ["FULL", "env_womb_rigid", "env_bed", "env_open", "no_twitches", "pairing_shuffle",
                  "no_weak_early_muscle"]
S35_PAIRS = [("womb vs bed", "FULL", "env_bed"), ("soft womb vs rigid womb", "FULL", "env_womb_rigid"),
             ("womb vs open", "FULL", "env_open"), ("twitches vs matched continuous", "FULL", "no_twitches"),
             ("touch-position pairing vs shuffled", "FULL", "pairing_shuffle"),
             ("weak early muscle vs strong", "FULL", "no_weak_early_muscle")]


def s35_sections(conds: dict) -> dict[str, list[str]]:
    sel = "metrics.final.body_map.single_part_fraction"
    return {
        "runtime": runtime_table(conds, S35_CONDITIONS),
        "body_map": body_map_table(conds, S35_CONDITIONS),
        "comparisons": comparison_lines(conds, S35_PAIRS, sel),
        "comparisons_si": comparison_lines(conds, S35_PAIRS, "metrics.final.body_map.mean_si"),
        "contacts": contact_table(conds, S35_CONDITIONS),
        "curve": curve_table(conds, S35_CONDITIONS),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("section", choices=["s35", "tables"])
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    conds = by_condition(load_rows(args.results))
    parts = s35_sections(conds)
    text = [f"<!-- generated {date.today().isoformat()} from {args.results} at commit {git_head()} -->"]
    for name, lines in parts.items():
        text += ["", f"### {name}", ""] + lines
    out = "\n".join(text) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
