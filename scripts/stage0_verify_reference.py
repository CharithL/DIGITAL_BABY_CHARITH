"""Re-run reference runs from their frozen grid snapshot and compare every output byte for byte.

Used for the speed-up rule (change log 34): the reference runs are re-run with the current code
from the exact configs in the reference grid's ``grid.json``, into a scratch folder, and each
compared file is checked by SHA-256. If any file differs, every numeric leaf of ``metrics.json``
is compared against the declared tolerance (|a - b| <= tol * max(1, |a|); integers and booleans
exactly) and the largest difference is reported.

    python scripts/stage0_verify_reference.py --grid runs/s35r --runs FULL_seed1 contact_collision_seed1 \
        --out runs/verify_speedup
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import _bootstrap  # noqa: F401  (threads + path)
from stage0_ablation import config_from_snapshot
from charith.baby.stage0.run import run_stage0

FILES = ("metrics.json", "events.jsonl", "final_maps.npz", "session.npz")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _leaves(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _leaves(v, f"{prefix}{k}.")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _leaves(v, f"{prefix}{i}.")
    else:
        yield prefix.rstrip("."), obj


def _rerun(grid_file: str, name: str, out: str) -> tuple[str, float]:
    grid = json.loads(Path(grid_file).read_text(encoding="utf-8"))
    entry = next(r for r in grid["runs"] if r["name"] == name)
    cfg = config_from_snapshot(entry)
    t0 = time.perf_counter()
    run_stage0(cfg, seed=entry["seed"], out_dir=Path(out) / name, condition=entry["condition"],
               meta={"seed_role": entry["seed_role"], "grid": entry["grid"], "verify_of": grid_file})
    return name, time.perf_counter() - t0


def compare(ref: Path, new: Path, tol: float) -> dict:
    files = sorted({p.name for p in ref.glob("steps_*.npz")}) + [f for f in FILES if (ref / f).exists()]
    res = {"identical": [], "different": [], "missing": []}
    for f in files:
        if not (new / f).exists():
            res["missing"].append(f)
        elif _sha(ref / f) == _sha(new / f):
            res["identical"].append(f)
        else:
            res["different"].append(f)
    if res["different"]:
        a = dict(_leaves(json.loads((ref / "metrics.json").read_text(encoding="utf-8"))))
        b = dict(_leaves(json.loads((new / "metrics.json").read_text(encoding="utf-8"))))
        worst, bad = 0.0, []
        for k, va in a.items():
            vb = b.get(k)
            if isinstance(va, bool) or isinstance(vb, bool) or isinstance(va, int) and isinstance(vb, int):
                if va != vb:
                    bad.append(k)
            elif isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                d = abs(va - vb) / max(1.0, abs(va))
                worst = max(worst, d)
                if d > tol:
                    bad.append(k)
            elif va != vb:
                bad.append(k)
        res["metrics_worst_rel_diff"] = worst
        res["metrics_out_of_tolerance"] = bad
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--grid", required=True, help="reference grid folder (holds grid.json and the run folders)")
    ap.add_argument("--runs", nargs="+", required=True, help="run names inside the reference grid")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=1e-9)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    grid_file = str(Path(a.grid) / "grid.json")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        times = dict(pool.map(_rerun, [grid_file] * len(a.runs), a.runs, [a.out] * len(a.runs)))
    ok = True
    for name in a.runs:
        res = compare(Path(a.grid) / name, Path(a.out) / name, a.tol)
        ident = not res["different"] and not res["missing"]
        ok &= ident or not res.get("metrics_out_of_tolerance", ["missing"])
        print(f"{name}: {times[name]:.1f}s, {len(res['identical'])} files identical, different {res['different']}, "
              f"missing {res['missing']}" + (f", worst metric rel. diff {res['metrics_worst_rel_diff']:.2e}, "
                                            f"out of tolerance {res['metrics_out_of_tolerance'][:5]}" if res["different"] else ""))
    print("RESULT:", "byte-identical" if ok and all(
        not compare(Path(a.grid) / n, Path(a.out) / n, a.tol)["different"] for n in a.runs) else
        ("within tolerance" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
