"""Run conditions x seeds (x an optional parameter grid) in parallel; one JSON line per run.

Examples::

    python scripts/stage0_ablation.py --group s35 --seeds heldout --steps 50000 --out runs/s35
    python scripts/stage0_ablation.py --conditions FULL env_bed --seeds 1,2 --steps 10000 --out runs/s1
    python scripts/stage0_ablation.py --conditions FULL --seeds calibration --out runs/cal \
        --grid '{"params.body_map.lambda_usage": [0, 4]}'
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import _bootstrap  # noqa: F401  (threads + path)
from charith.baby.stage0.config import load_conditions, load_config
from charith.baby.stage0.log import to_native
from charith.baby.stage0.run import run_stage0


def _merge(base: dict, extra: dict) -> dict:
    out = json.loads(json.dumps(base))
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _dotted(key: str, value) -> dict:
    node: dict = {}
    parts = key.split(".")
    cur = node
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value
    return node


def grid_points(grid: dict) -> list[tuple[str, dict]]:
    if not grid:
        return [("", {})]
    keys = sorted(grid)
    points = []
    for values in itertools.product(*(grid[k] for k in keys)):
        over: dict = {}
        for k, v in zip(keys, values):
            over = _merge(over, _dotted(k, v))
        label = ",".join(f"{k.split('.')[-1]}={json.dumps(v, separators=(',', ':'))}" for k, v in zip(keys, values))
        points.append((label, over))
    return points


def _one(condition: str, seed: int, steps: int | None, out: str, overrides: dict, seed_role: str,
         label: str = "", config: str | None = None) -> dict:
    over = dict(overrides)
    if steps:
        over["total_steps"] = steps
    cfg = load_config(config, condition=condition, overrides=over or None)
    tag = f"_{hashlib.sha256(label.encode()).hexdigest()[:8]}" if label else ""
    run_dir = Path(out) / f"{condition}{tag}_seed{seed}"
    t0 = time.perf_counter()
    result = run_stage0(cfg, seed=seed, out_dir=run_dir, condition=condition,
                        meta={"seed_role": seed_role, "grid": label})
    return {"condition": condition, "grid": label, "seed": seed, "seed_role": seed_role,
            "steps": cfg.total_steps, "config_digest": cfg.digest(), "run_dir": str(run_dir),
            "wall_s": time.perf_counter() - t0,
            "mean_wall_s_per_1000_steps": result["mean_wall_s_per_1000_steps"],
            "metrics": result["metrics"]}


def parse_seeds(text: str, conds) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for part in text.split(","):
        part = part.strip()
        if part == "heldout":
            out += [(s, "heldout") for s in conds.heldout_seeds]
        elif part == "calibration":
            out += [(s, "calibration") for s in conds.calibration_seeds]
        elif part:
            s = int(part)
            role = "calibration" if s in conds.calibration_seeds else "heldout"
            out.append((s, role))
    return out


def main(argv: list[str] | None = None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--conditions", nargs="*", default=[])
    ap.add_argument("--group", default=None, help="condition group from conditions.yaml")
    ap.add_argument("--seeds", default="heldout", help="heldout, calibration, or a comma list")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", default=None, help="JSONL file (default: <out>/results.jsonl)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--set", default="{}", help="JSON overrides applied to every run")
    ap.add_argument("--grid", default="{}", help='JSON {"dotted.key": [values, ...]}: cartesian grid')
    ap.add_argument("--config", default=None, help="YAML overrides (e.g. configs/stage0/calibrated.yaml)")
    args = ap.parse_args(argv)
    conds = load_conditions()
    names = list(args.conditions) + (list(conds.group(args.group)) if args.group else [])
    if not names:
        ap.error("give --conditions or --group")
    seeds = parse_seeds(args.seeds, conds)
    overrides = json.loads(args.set)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results_path = Path(args.results) if args.results else out / "results.jsonl"
    points = grid_points(json.loads(args.grid))
    jobs = [(c, s, role, label, _merge(overrides, extra))
            for c in names for label, extra in points for s, role in seeds]
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool, open(results_path, "a", encoding="utf-8") as fh:
        futures = {pool.submit(_one, c, s, args.steps, str(out), over, role, label, args.config): (c, s, label)
                   for c, s, role, label, over in jobs}
        for fut in as_completed(futures):
            c, s, label = futures[fut]
            row = fut.result()
            rows.append(row)
            fh.write(json.dumps(to_native(row), sort_keys=True) + "\n")
            fh.flush()
            print(f"done {c} {label} seed {s}: {row['wall_s']:.1f}s", flush=True)
    return rows


if __name__ == "__main__":
    main()
