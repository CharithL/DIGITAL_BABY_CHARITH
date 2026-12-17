"""Stage B: raise one CHARITH through nursery sessions and test which words it grounded.

Examples::

    python scripts/stageB_run.py --sessions 4 --steps 300 --support 0.3 --ablations --replay-control
    python scripts/stageB_run.py --caregiver ollama --model qwen3:14b --sessions 4 --steps 100 --first-seed 31

Both learners are attached live; the gate is judged from what CHARITH perceives. The evaluator then
plays each object and colour word as sound and scores CHARITH's pick (looking-while-listening), and
reports meaning purity: how much of each true word's bound experience was the right thing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from charith.baby.language.checkpoint import check_perception, load_mind, perception_of, save_mind
from charith.baby.language.stageb import run_stageB
from charith.baby.nursery.session import git_state

ABLATIONS = ("gate", "gate_dominance", "gate_joint", "gate_contingent", "word_learning")


def brief(r: dict) -> dict:
    pu, c = r["purity"], r["comprehension"]
    return {"bindings": r["bindings"], "purity_shape": pu["shape"]["mean_p_true"],
            "shape_words_known": pu["shape"]["words_known"],
            "purity_colour": pu["colour"]["mean_p_true"], "colour_words_known": pu["colour"]["words_known"],
            "comprehension_shape": f"{c['shape']['correct']}/{c['shape']['items']}",
            "comprehension_colour": f"{c['colour']['correct']}/{c['colour']['items']}"}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--code-seed", type=int, default=7)
    ap.add_argument("--caregiver", default="scripted", choices=("scripted", "ollama"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--support", type=float, default=None)
    ap.add_argument("--ablations", action="store_true", help="rerun with each gate flag off (scripted only)")
    ap.add_argument("--replay-control", action="store_true",
                    help="raise a second CHARITH on replays of the first one's caregiver")
    ap.add_argument("--bare-words", action="store_true",
                    help="nursery flag caregiver_bare_words: the caregiver sometimes says one word alone")
    ap.add_argument("--stageA-set", default=None, help='JSON flag overrides for Stage A, e.g. {"known_words_whole": true}')
    ap.add_argument("--nursery-config", default=None, help="e.g. configs/nursery/mixed_colours.yaml")
    ap.add_argument("--from-mind", default=None,
                    help="keep raising a saved CHARITH (a mind.pkl checkpoint) instead of a new one")
    ap.add_argument("--note", default="", help="a line saved with the checkpoint")
    ap.add_argument("--out", default="runs/stageB/latest")
    a = ap.parse_args(argv)
    out = Path(a.out)
    nov: dict = {"caregiver": {"backend": a.caregiver}}
    if a.model:
        nov["caregiver"]["ollama"] = {"model": a.model}
    if a.bare_words:
        nov["flags"] = {"caregiver_bare_words": True}
    if a.support is not None:
        nov["caregiver"]["support"] = a.support
    kw = dict(sessions=a.sessions, steps=a.steps, code_seed=a.code_seed, nursery_over=nov,
              first_seed=a.first_seed, nursery_file=a.nursery_config,
              a_over={"flags": json.loads(a.stageA_set)} if a.stageA_set else None)
    gs = git_state()
    parent, prior, start = None, [], None
    if a.from_mind:
        start, meta = load_mind(a.from_mind, code_seed=a.code_seed)
        parent, prior = str(a.from_mind), meta["sessions"]
        if a.stageA_set:
            raise SystemExit("--stageA-set can't change a loaded mind's Stage A flags")

    def keep(r: dict, where: Path, note: str) -> dict:
        """Save the mind this run raised (never overwriting) and drop objects from the result."""
        mind, world = r.pop("mind"), r.pop("world")
        if start is not None:
            check_perception(meta, world)
        m = save_mind(where / "mind.pkl", mind, code_seed=a.code_seed, git_commit=gs.get("git_commit"),
                      sessions=prior + r["session_rows"], note=note, parent=parent,
                      perception=perception_of(world))
        r["checkpoint"] = {"path": str(where / "mind.pkl"), "stats": m["stats"]}
        return r

    res = {"args": vars(a), **gs,
           "full": keep(run_stageB(**kw, out=out / "live", mind=start), out / "live", a.note)}
    print("full:", json.dumps(brief(res["full"])))
    print("gate log:", res["full"]["gate_log"])
    print("grounded shape words:", [(g["word"], g["means"], g["p"], g["n"]) for g in res["full"]["grounded_shape"]])
    print("grounded colour words:", [(g["word"], g["means"], g["p"], g["n"]) for g in res["full"]["grounded_colour"]])
    if a.replay_control:
        kw_r = {**kw, "first_seed": a.first_seed + 100}
        start_r = load_mind(a.from_mind, code_seed=a.code_seed)[0] if a.from_mind else None  # same start
        res["replay"] = keep(run_stageB(**kw_r, out=out / "replay", replay_from=out / "live", mind=start_r),
                             out / "replay", "replay control")
        print("replay control:", json.dumps(brief(res["replay"])))
    if a.ablations:
        res["ablations"] = {}
        for f in ABLATIONS:
            r = run_stageB(**kw, b_over={"flags": {f: False}})
            r.pop("mind"), r.pop("world")
            res["ablations"][f] = r
            print(f"{f}=off:", json.dumps(brief(r)))
    out.mkdir(parents=True, exist_ok=True)
    (out / "stageB_results.json").write_text(json.dumps(res, indent=1, default=str))
    print(f"results: {out / 'stageB_results.json'}")
    return res


if __name__ == "__main__":
    main()
