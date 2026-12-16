"""Run one Stage 0 simulation and write ``<out>/<run_id>/``.

Example::

    python scripts/stage0_run.py --condition FULL --seed 1 --steps 2000 --out runs
"""
from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401  (threads + path)
from charith.baby.stage0.config import load_config
from charith.baby.stage0.provenance import git_state
from charith.baby.stage0.run import run_stage0


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None, help="YAML file of overrides on top of the defaults")
    ap.add_argument("--condition", default="FULL", help="named condition from conditions.yaml")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=None, help="override total_steps")
    ap.add_argument("--out", default="runs", help="parent folder for the run folder")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--no-checkpoint", action="store_true",
                    help="do not save the weekly run checkpoint (a crashed run then cannot resume)")
    ap.add_argument("--resume", action="store_true",
                    help="continue the run folder from its last weekly checkpoint (starts afresh without one)")
    args = ap.parse_args(argv)
    overrides = {"total_steps": args.steps} if args.steps else None
    cfg = load_config(args.config, condition=args.condition, overrides=overrides)
    run_id = args.run_id or f"{args.condition}_seed{args.seed}_{cfg.total_steps}"
    result = run_stage0(cfg, seed=args.seed, out_dir=f"{args.out}/{run_id}",
                        condition=args.condition, meta=git_state(),
                        checkpoint=not args.no_checkpoint, resume=args.resume)
    print(json.dumps(result, indent=1, default=str))
    return result


if __name__ == "__main__":
    main()
