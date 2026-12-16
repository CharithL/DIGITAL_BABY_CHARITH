"""Summarise nursery run folders and print a transcript.

Example::

    python scripts/nursery_report.py runs/nursery/scripted_seed1_200 --transcript 40
"""
from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from charith.baby.nursery.report import load_steps, summarise, transcript


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", help="run folders")
    ap.add_argument("--transcript", type=int, default=0, help="print the first N turns")
    args = ap.parse_args(argv)
    for run in args.runs:
        recs = load_steps(run)
        print(f"== {run}")
        if args.transcript:
            print(transcript(recs, args.transcript))
        print(json.dumps(summarise(recs), indent=1))


if __name__ == "__main__":
    main()
