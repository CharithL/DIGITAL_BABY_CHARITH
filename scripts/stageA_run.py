"""Stage A: find word boundaries and function words in caregiver speech from statistics alone.

Examples::

    python scripts/stageA_run.py --live 8 --steps 300                       # scripted nursery sessions, learner attached live
    python scripts/stageA_run.py --corpus "runs/nursery/qwen3-14b_*/steps.jsonl"   # learn from recorded Ollama sessions
    python scripts/stageA_run.py --live 8 --ablations                        # every flag off in turn

Learning is prequential (each utterance is segmented before it is learned from), so every score is
on speech the learner had not yet counted. The Saffran et al. (1996) syllable-stream test runs too.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from charith.baby.language.config import load_config, digest
from charith.baby.language.evaluate import baselines, load_corpus, run_prequential, saffran_test
from charith.baby.language.hook import HearingLearner
from charith.baby.language.sequence import SequenceLearner
from charith.baby.nursery.config import load_config as nursery_config
from charith.baby.nursery.session import git_state, run_session


def live_corpus(n: int, steps: int, out: Path) -> list[str]:
    """Run scripted nursery sessions with a learner attached (shows the live hook works) and
    return their logs, which also serve as the evaluation corpus."""
    paths = []
    probe = HearingLearner(SequenceLearner(load_config()))
    for s in range(1, n + 1):
        d = out / "sessions" / f"scripted_seed{s}_{steps}"
        run_session(nursery_config(overrides={"steps": steps}), s, d, learners=[probe])
        paths.append(str(d / "steps.jsonl"))
    print(f"live hook: learner heard {probe.learner.state()}")
    return paths


def evaluate(cfg: dict, corpus: list[dict]) -> dict:
    return run_prequential(SequenceLearner(cfg), corpus)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", nargs="*", default=None, help="steps.jsonl globs")
    ap.add_argument("--live", type=int, default=0, help="run this many scripted nursery sessions")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--set", default=None, help="JSON overrides for configs/stageA/default.yaml")
    ap.add_argument("--ablations", action="store_true", help="also run with each flag flipped")
    ap.add_argument("--out", default="runs/stageA/latest")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(overrides=json.loads(args.set) if args.set else None)
    paths = []
    if args.live:
        paths += live_corpus(args.live, args.steps, out)
    for g in args.corpus or []:
        paths += sorted(glob.glob(g))
    if not paths:
        ap.error("give --live N or --corpus")
    corpus = load_corpus(paths)
    res = {"config": cfg, "config_digest": digest(cfg), "sources": paths, **git_state(),
           "full": evaluate(cfg, corpus), "baselines": baselines(corpus), "saffran": saffran_test(cfg)}
    if args.ablations:
        res["ablations"] = {}
        for flag, val in cfg["flags"].items():
            c = copy.deepcopy(cfg)
            c["flags"][flag] = not val
            r = evaluate(c, corpus)
            res["ablations"][f"{flag}={not val}"] = {**r["overall"], "function_word_precision_at_k":
                                                     r["function_word_precision_at_k"],
                                                     "function_word_top": r["function_word_top"]}
    (out / "stageA_results.json").write_text(json.dumps(res, indent=1))
    f = res["full"]
    print(f"utterances {f['utterances']}  overall {f['overall']}")
    print(f"final block {f['final_block']}")
    print(f"baselines {res['baselines']}")
    print(f"function words top: {f['function_word_top']}  P@10 {f['function_word_precision_at_k']}")
    print(f"top words: {f['top_words']}")
    print(f"examples: {f['examples'][:4]}")
    print(f"saffran: {res['saffran']}")
    for k, v in res.get("ablations", {}).items():
        print(f"ablation {k}: F1 {v['boundary_f1']} token F1 {v['token_f1']} FW P@10 {v['function_word_precision_at_k']}")
    print(f"results: {out / 'stageA_results.json'}")
    return res


if __name__ == "__main__":
    main()
