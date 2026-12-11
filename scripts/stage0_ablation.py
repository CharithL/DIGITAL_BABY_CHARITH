"""Run conditions x seeds (x an optional parameter grid) in parallel; one JSON line per run.

Examples::

    python scripts/stage0_ablation.py --group s35 --seeds heldout --steps 50000 --out runs/s35
    python scripts/stage0_ablation.py --conditions FULL env_bed --seeds 1,2 --steps 10000 --out runs/s1
    python scripts/stage0_ablation.py --conditions FULL --seeds calibration --out runs/cal \
        --grid '{"params.body_map.lambda_usage": [0, 4]}'

Provenance (review section 5): every run's full config is resolved once, at launch, and written
to ``<out>/grid.json`` together with the git commit, the dirty flag and the numerical stack.
Workers build their config from that snapshot only, so editing ``default.yaml`` mid-grid cannot
mix configs. A dirty working tree is refused unless ``--allow-dirty`` is given, in which case
the full diff (untracked files included) is saved as ``<out>/dirty.patch``. A folder that
already holds a ``grid.json`` is never reused for a new grid.

Each run saves a checkpoint after every gestational week (``--no-checkpoint`` turns this off).
After a crash or a machine restart, ``--resume --out <same folder>`` continues the grid: runs in
the results file are kept and the others continue from their last checkpoint, with outputs
identical to an uninterrupted run (change log 57). Resuming needs the commit the grid was
launched from.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import _bootstrap  # noqa: F401  (threads + path)
from charith.baby.stage0.config import Stage0Config, load_conditions, load_config
from charith.baby.stage0.log import to_native
from charith.baby.stage0.provenance import dirty_patch, numerical_stack, provenance
from charith.baby.stage0.run import run_stage0

GRID_FILE = "grid.json"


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


def run_name(condition: str, label: str, seed: int) -> str:
    tag = f"_{hashlib.sha256(label.encode()).hexdigest()[:8]}" if label else ""
    return f"{condition}{tag}_seed{seed}"


def rung_overrides(rung: str) -> dict:
    """Exposure rung (change log 37) and the step count it implies."""
    P = load_config().p(f"exposure.{rung}")
    return {"exposure": rung, "total_steps": int(P["segments"]) * int(P["segment_steps"])}


def resolve_runs(names, points, seeds, overrides: dict, steps: int | None, config: str | None) -> list[dict]:
    """Every run's full config, resolved now (the only time ``default.yaml`` is read)."""
    runs = []
    for c in names:
        for label, extra in points:
            over = _merge(overrides, extra)
            if steps:
                over["total_steps"] = steps
            cfg = load_config(config, condition=c, overrides=over or None)
            if cfg.exposure != "legacy":
                P = cfg.p(f"exposure.{cfg.exposure}")
                need = int(P["segments"]) * int(P["segment_steps"])
                if cfg.total_steps != need:
                    raise SystemExit(f"{c}: rung {cfg.exposure} needs total_steps {need}, got {cfg.total_steps} "
                                     f"(use --rung, or legacy exposure for a free step count)")
            for s, role in seeds:
                runs.append({"name": run_name(c, label, s), "condition": c, "grid": label, "seed": int(s),
                             "seed_role": role, "digest": cfg.digest(), "config": cfg.to_dict()})
    names_seen = [r["name"] for r in runs]
    if len(set(names_seen)) != len(names_seen):
        raise SystemExit("duplicate run names in this grid")
    return runs


def config_from_snapshot(entry: dict) -> Stage0Config:
    """The run's config exactly as resolved at launch; ``default.yaml`` is not read."""
    cfg = Stage0Config(**entry["config"])
    if cfg.digest() != entry["digest"]:
        raise RuntimeError(f"config snapshot of {entry['name']} does not match its digest")
    return cfg


def _one(grid_file: str, name: str, checkpoint: bool = True, resume: bool = False) -> dict:
    grid = json.loads(Path(grid_file).read_text(encoding="utf-8"))
    entry = next(r for r in grid["runs"] if r["name"] == name)
    cfg = config_from_snapshot(entry)
    prov = grid["provenance"]
    run_dir = Path(grid_file).parent / name
    t0 = time.perf_counter()
    result = run_stage0(cfg, seed=entry["seed"], out_dir=run_dir, condition=entry["condition"],
                        meta={"seed_role": entry["seed_role"], "grid": entry["grid"],
                              "git_commit": prov["git_commit"], "git_dirty": prov["git_dirty"],
                              "grid_file": GRID_FILE},
                        checkpoint=checkpoint, resume=resume)
    return {"condition": entry["condition"], "grid": entry["grid"], "seed": entry["seed"],
            "seed_role": entry["seed_role"], "steps": cfg.total_steps, "config_digest": entry["digest"],
            "git_commit": prov["git_commit"], "git_dirty": prov["git_dirty"], "run_dir": str(run_dir),
            "wall_s": time.perf_counter() - t0, "stack": numerical_stack(),   # the worker's own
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
        elif part in conds.seed_sets:                      # any named seed set, e.g. heldout_r2
            out += [(s, "calibration" if part.startswith("calibration") else "heldout") for s in conds.seeds(part)]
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
    ap.add_argument("--rung", default=None, help="exposure rung (R0, R1, R2, test): sets exposure and total_steps")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="launch from a dirty tree and save the full diff as <out>/dirty.patch")
    ap.add_argument("--no-checkpoint", action="store_true",
                    help="do not save the weekly run checkpoints (a crashed run then cannot resume)")
    ap.add_argument("--resume", action="store_true",
                    help="continue the grid already in --out: runs listed in its results file are kept, the "
                         "others continue from their last weekly checkpoint (or start again without one)")
    args = ap.parse_args(argv)
    if args.resume:
        return _resume(args)
    if args.rung and args.steps:
        ap.error("--rung fixes the step count; do not pass --steps with it")
    conds = load_conditions()
    names = list(args.conditions) + (list(conds.group(args.group)) if args.group else [])
    if not names:
        ap.error("give --conditions or --group")
    out = Path(args.out)
    grid_file = out / GRID_FILE
    if grid_file.exists():
        raise SystemExit(f"{grid_file} exists: one grid per folder, choose a new --out")
    prov = provenance()
    if prov["git_dirty"] and not args.allow_dirty:
        raise SystemExit("working tree is dirty: commit first, or pass --allow-dirty to save the diff with the grid")
    base = json.loads(args.set)
    if args.rung:
        base = _merge(rung_overrides(args.rung), base)
    runs = resolve_runs(names, grid_points(json.loads(args.grid)), parse_seeds(args.seeds, conds),
                        base, args.steps, args.config)
    out.mkdir(parents=True, exist_ok=True)
    if prov["git_dirty"]:
        (out / "dirty.patch").write_text(dirty_patch(), encoding="utf-8", newline="\n")
    grid_file.write_text(json.dumps(to_native({"argv": sys.argv if argv is None else argv,
                                               "provenance": prov, "runs": runs}), sort_keys=True, indent=1),
                         encoding="utf-8", newline="\n")
    results_path = Path(args.results) if args.results else out / "results.jsonl"
    return _execute(grid_file, [r["name"] for r in runs], results_path, args.jobs,
                    checkpoint=not args.no_checkpoint, resume=False)


def _resume(args) -> list[dict]:
    """Continue an interrupted grid with the launch's own config snapshots. The code must be the
    commit the grid was launched from, or the resumed runs would mix code versions."""
    grid_file = Path(args.out) / GRID_FILE
    if not grid_file.exists():
        raise SystemExit(f"{grid_file} does not exist: nothing to resume")
    grid = json.loads(grid_file.read_text(encoding="utf-8"))
    prov = provenance()
    if prov["git_commit"] != grid["provenance"]["git_commit"]:
        raise SystemExit(f"grid was launched at {grid['provenance']['git_commit']}, the tree is at "
                         f"{prov['git_commit']}: check that commit out to resume")
    if prov["git_dirty"] and not args.allow_dirty:
        raise SystemExit("working tree is dirty: commit first, or pass --allow-dirty")
    results_path = Path(args.results) if args.results else Path(args.out) / "results.jsonl"
    done = set()
    if results_path.exists():
        done = {Path(json.loads(line)["run_dir"]).name
                for line in results_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    todo = [r["name"] for r in grid["runs"] if r["name"] not in done]
    print(f"resume: {len(done)} runs done, {len(todo)} to go", flush=True)
    return _execute(grid_file, todo, results_path, args.jobs, checkpoint=not args.no_checkpoint, resume=True)


def _execute(grid_file: Path, names: list[str], results_path: Path, jobs: int,
             checkpoint: bool, resume: bool) -> list[dict]:
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool, open(results_path, "a", encoding="utf-8") as fh:
        futures = {pool.submit(_one, str(grid_file), n, checkpoint, resume): n for n in names}
        for fut in as_completed(futures):
            row = fut.result()
            rows.append(row)
            fh.write(json.dumps(to_native(row), sort_keys=True) + "\n")
            fh.flush()
            print(f"done {futures[fut]}: {row['wall_s']:.1f}s", flush=True)
    return rows


if __name__ == "__main__":
    main()
