"""Run one nursery session and write ``<out>/<run_id>/`` (header.json, steps.jsonl, summary.json).

Examples::

    python scripts/nursery_run.py --steps 200 --seed 1                      # scripted caregiver, no model needed
    python scripts/nursery_run.py --caregiver ollama --model qwen3:14b      # local Ollama caregiver (free)
    python scripts/nursery_run.py --caregiver replay --replay runs/nursery/<run>/steps.jsonl
    python scripts/nursery_run.py --set '{"flags": {"caregiver_sees_gaze": false}}'
"""
from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401  (threads + path)
from charith.baby.nursery.config import load_config
from charith.baby.nursery.report import load_steps, transcript
from charith.baby.nursery.session import run_session


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None, help="YAML file of overrides on top of the defaults")
    ap.add_argument("--set", default=None, help="JSON overrides, e.g. '{\"flags\": {\"babble\": false}}'")
    ap.add_argument("--caregiver", choices=("scripted", "ollama", "replay"), default=None)
    ap.add_argument("--model", default=None, help="Ollama model (implies --caregiver ollama)")
    ap.add_argument("--host", default=None, help="Ollama host, default http://localhost:11434")
    ap.add_argument("--replay", default=None, help="steps.jsonl to replay (implies --caregiver replay)")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="runs/nursery")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--show", type=int, default=20, help="print the first N turns of the transcript")
    args = ap.parse_args(argv)

    over: dict = json.loads(args.set) if args.set else {}
    cg = over.setdefault("caregiver", {})
    if args.model:
        cg.setdefault("ollama", {})["model"] = args.model
        args.caregiver = args.caregiver or "ollama"
    if args.host:
        cg.setdefault("ollama", {})["host"] = args.host
    if args.replay:
        cg["replay_log"] = args.replay
        args.caregiver = args.caregiver or "replay"
    if args.caregiver:
        cg["backend"] = args.caregiver
    if args.steps:
        over["steps"] = args.steps
    cfg = load_config(args.config, over)
    backend = cfg["caregiver"]["backend"] if cfg["flags"]["caregiver"] else "alone"
    tag = cfg["caregiver"]["ollama"]["model"].replace(":", "-").replace("/", "-") if backend == "ollama" else backend
    if backend == "replay":   # name replays after their source, so two replays never share a folder
        from pathlib import Path
        tag = "replay-" + Path(cfg["caregiver"]["replay_log"]).parent.name
    run_id = args.run_id or f"{tag}_seed{args.seed}_{cfg['steps']}"
    out = f"{args.out}/{run_id}"
    summary = run_session(cfg, args.seed, out)
    if args.show:
        print(transcript(load_steps(out), args.show))
        print("...")
    print(json.dumps(summary, indent=1))
    print(f"run folder: {out}")
    return summary


if __name__ == "__main__":
    main()
