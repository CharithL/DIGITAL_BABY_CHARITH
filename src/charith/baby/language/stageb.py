"""Stage B runs and tests. The evaluator may read names and truth; CHARITH never does.

``run_stageB`` raises one CHARITH through several nursery sessions (stable perceptual codes via
``world.code_seed``), with both learners attached live. ``comprehension_test`` then plays each
object word and colour word as sound, lets CHARITH pick a thing from a test scene that holds one
of each shape (or colour), and scores the pick against the truth: a looking-while-listening test.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from ..nursery.config import load_config as nursery_config
from ..nursery.session import run_session
from ..nursery.world import Nursery
from .config import load_config as stageA_config
from .sequence import SequenceLearner
from .words import InfantMind, WordLearner
from pathlib import Path as _P
import yaml

STAGEB_YAML = _P(__file__).resolve().parents[4] / "configs" / "stageB" / "default.yaml"


def stageB_config(overrides: dict | None = None) -> dict:
    from ..nursery.config import _merge
    cfg = yaml.safe_load(open(STAGEB_YAML, encoding="utf-8"))
    return _merge(cfg, overrides) if overrides else cfg


def _test_scene(world: Nursery, kind: str) -> tuple[list[dict], dict]:
    """One test item per distinct shape (or colour): slot, codes, and the gold word."""
    seen, percept, gold = set(), [], {}
    for oid, o in world.objects.items():
        key = o.name if kind == "shape" else o.colour
        if key in seen:
            continue
        seen.add(key)
        slot = len(percept)
        percept.append({"slot": slot, "shape": world._shape_code[o.shape],
                        "colour": world._colour_code[o.colour]})
        gold[key] = slot
    return percept, gold


def comprehension_test(mind: InfantMind, world: Nursery) -> dict:
    out = {}
    for kind in ("shape", "colour"):
        percept, gold = _test_scene(world, kind)
        rows = {}
        for word, slot in gold.items():
            pick = mind.words.comprehend(word.replace(" ", ""), percept, kind)
            rows[word] = pick == slot
        out[kind] = {"correct": sum(rows.values()), "items": len(rows), "chance": round(1 / len(rows), 3),
                     "by_word": rows}
    return out


def meaning_purity(mind: InfantMind, world: Nursery) -> dict:
    """For each true object and colour word, as CHARITH would hear it: how much of the word's
    bound experience was the right shape (or colour). Graded, unlike the comprehension pick."""
    out = {}
    for kind, words, codes in (("shape", {o.name: o.shape for o in world.objects.values()}, world._shape_code),
                               ("colour", {o.colour: o.colour for o in world.objects.values()}, world._colour_code)):
        rows = {}
        for w, feat in words.items():
            m = mind.words.meaning(w, kind)
            rows[w] = {"p_true": m.get(codes[feat], {}).get("p", 0.0), "n": mind.words.n_bound.get(w, 0)}
        known = [r["p_true"] for r in rows.values() if r["n"] >= mind.words.p["min_bindings"]]
        out[kind] = {"mean_p_true": round(sum(known) / len(known), 3) if known else 0.0,
                     "words_known": len(known), "words": len(rows), "by_word": rows}
    return out


def decode_grounded(mind: InfantMind, world: Nursery, kind: str = "shape", top: int = 12) -> list[dict]:
    inv = {v: k for k, v in (world._shape_code if kind == "shape" else world._colour_code).items()}
    return [{**r, "means": inv.get(r["code"])} for r in mind.words.grounded(kind)[:top]]


def run_stageB(sessions: int, steps: int, code_seed: int = 7, nursery_over: dict | None = None,
               b_over: dict | None = None, a_over: dict | None = None, out: Path | None = None,
               first_seed: int = 1, replay_from: Path | None = None,
               nursery_file: str | None = None, mind: InfantMind | None = None) -> dict:
    """``replay_from``: a folder of an earlier run_stageB (``out``); each session then replays the
    caregiver of the same-numbered session there, blind to this CHARITH (the replay control).

    ``mind``: carry on raising this CHARITH (e.g. one loaded from a checkpoint) instead of a new
    one. The result holds the mind itself under ``"mind"``, the world used for the tests under
    ``"world"``, and one lineage row per session under ``"session_rows"``, so the caller can save
    a checkpoint (``language/checkpoint.py``)."""
    ncfg = nursery_config(nursery_file, overrides={"steps": steps, "world": {"code_seed": code_seed},
                                     **(nursery_over or {})})
    if mind is None:
        seq = SequenceLearner(stageA_config(overrides=a_over))
        mind = InfantMind(seq, WordLearner(stageB_config(b_over), seq))
    summaries, rows = [], []
    for s in range(first_seed, first_seed + sessions):
        d = out / f"session_seed{s}" if out else None
        cfg_s = ncfg
        if replay_from is not None:
            cfg_s = copy.deepcopy(ncfg)
            cfg_s["caregiver"]["backend"] = "replay"
            cfg_s["caregiver"]["replay_log"] = str(Path(replay_from) / f"session_seed{s - 100}" / "steps.jsonl")
        summ = run_session(cfg_s, s, d, learners=[mind])
        summaries.append(summ)
        rows.append({"run_dir": str(d) if d else None, "seed": s, "backend": summ.get("caregiver_backend"),
                     "model": summ.get("caregiver_model"), "turns": steps,
                     "nursery_file": nursery_file, "bindings_after": int(mind.words.n_events)})
    world = Nursery(ncfg, np.random.default_rng(0))  # same codes (code_seed); used for the test only
    return {"sessions": sessions, "steps": steps, "code_seed": code_seed,
            "gate_log": dict(mind.words.gate_log), "bindings": mind.words.n_events,
            "comprehension": comprehension_test(mind, world),
            "purity": meaning_purity(mind, world),
            "grounded_shape": decode_grounded(mind, world, "shape"),
            "grounded_colour": decode_grounded(mind, world, "colour"),
            "nursery": [{k: s[k] for k in ("joint_attention_rate", "gate_candidates")} for s in summaries],
            "session_rows": rows, "mind": mind, "world": world}
