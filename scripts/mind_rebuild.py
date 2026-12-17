"""Rebuild CHARITH's brain from nursery session logs and save it as a checkpoint.

Example (test 5 run B, the four live qwen3 sessions, in order)::

    python scripts/mind_rebuild.py runs/stageB/t5_B/live --out runs/minds/t5_B.pkl --note "test 5 run B"

Each argument is a session folder (``header.json`` + ``steps.jsonl``) or a folder holding
``session_seed*`` folders, which are taken in seed order. Sessions are replayed into one mind in
that order (one CHARITH living through them), each checked turn by turn against its log. Nothing is
saved if any session fails the check, and an existing checkpoint is never overwritten.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from charith.baby.language.checkpoint import mind_stats, new_mind, rebuild_mind_from_logs, save_mind
from charith.baby.language.stageb import comprehension_test, decode_grounded, meaning_purity
from charith.baby.nursery.session import git_state
from charith.baby.nursery.world import Nursery


def session_dirs(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        if (p / "header.json").exists():
            out.append(p)
        else:
            kids = [d for d in p.iterdir() if d.is_dir() and (d / "header.json").exists()]
            num = lambda d: int(m.group(1)) if (m := re.search(r"(\d+)$", d.name)) else 0
            out.extend(sorted(kids, key=num))
    if not out:
        raise SystemExit("no session folders found")
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True, type=Path, help="new checkpoint file (.pkl)")
    ap.add_argument("--note", default="")
    ap.add_argument("--stageA-set", default=None, help='JSON Stage A overrides the run used, e.g. {"flags": {"known_words_whole": true}}')
    ap.add_argument("--stageB-set", default=None, help="JSON Stage B overrides the run used")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; checkpoints are never overwritten")
    dirs = session_dirs(a.runs)
    print(f"replaying {len(dirs)} sessions:", *[str(d) for d in dirs], sep="\n  ")
    mind = new_mind(json.loads(a.stageA_set) if a.stageA_set else None,
                    json.loads(a.stageB_set) if a.stageB_set else None)
    mind, rep = rebuild_mind_from_logs(dirs, mind)
    for r in rep["sessions"]:
        print(f"  seed {r['seed']}: {r['turns']} turns, matched={r['matched']}"
              + (f" (first mismatch turn {r['first_mismatch_turn']})" if not r["matched"] else "")
              + f", bindings so far {r['bindings_after']}, logged at {str(r['logged_commit'])[:7]}")
    if not rep["ok"]:
        print("NOT SAVED: the replay does not reproduce the log (code changed since the run?). "
              "Re-run this script from a checkout of the logged commit.", file=sys.stderr)
        sys.exit(1)
    header = json.loads((dirs[0] / "header.json").read_text(encoding="utf-8"))
    world = Nursery(header["config"], np.random.default_rng(0))
    meta = save_mind(a.out, mind, code_seed=header["config"]["world"].get("code_seed"),
                     git_commit=git_state()["git_commit"], sessions=rep["sessions"],
                     note=a.note or f"rebuilt from {len(dirs)} logged sessions",
                     perception=rep["perception"])
    res = {"checkpoint": str(a.out), "stats": mind_stats(mind),
           "comprehension": comprehension_test(mind, world), "purity": meaning_purity(mind, world),
           "grounded_shape": decode_grounded(mind, world, "shape"),
           "grounded_colour": decode_grounded(mind, world, "colour")}
    print("saved:", a.out, "and", a.out.name + ".json")
    print("stats:", json.dumps(res["stats"]))
    print("grounded shape words:", [(g["word"], g["means"], g["p"], g["n"]) for g in res["grounded_shape"]])
    print("grounded colour words:", [(g["word"], g["means"], g["p"], g["n"]) for g in res["grounded_colour"]])
    c = res["comprehension"]
    print(f"comprehension: shape {c['shape']['correct']}/{c['shape']['items']}, "
          f"colour {c['colour']['correct']}/{c['colour']['items']}")
    a.out.with_name(a.out.name + ".eval.json").write_text(json.dumps(res, indent=1, default=str))
    return res


if __name__ == "__main__":
    main()
