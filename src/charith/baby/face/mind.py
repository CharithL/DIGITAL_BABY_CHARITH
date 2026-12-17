"""Persistence and evaluator-only projections of the two existing learners."""
from __future__ import annotations

import pickle
from pathlib import Path

from ..language.config import load_config as stageA_config
from ..language.sequence import SequenceLearner
from ..language.stageb import decode_grounded, stageB_config
from ..language.words import InfantMind, WordLearner
from ..nursery.world import Nursery


def new_mind() -> InfantMind:
    seq = SequenceLearner(stageA_config())
    return InfantMind(seq, WordLearner(stageB_config(), seq))


def save_mind(path: Path, mind: InfantMind, code_seed: int, git_commit: str | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as f:
        pickle.dump({"version": 1, "code_seed": code_seed, "git_commit": git_commit,
                     "mind": mind}, f, protocol=pickle.HIGHEST_PROTOCOL)
    temp.replace(path)


def load_mind(path: Path, code_seed: int) -> InfantMind:
    # Local, trusted checkpoints only. This path is never supplied by the browser.
    with path.open("rb") as f:
        saved = pickle.load(f)
    if saved["version"] != 1:
        raise ValueError("unsupported mind version")
    if saved["code_seed"] != code_seed:
        raise ValueError("mind saved with a different code_seed (choose another file or --fresh-mind)")
    return saved["mind"]


class Readout:
    def __init__(self, mind: InfantMind, world: Nursery):
        self.mind = mind
        self.world = world
        self.bindings = mind.words.n_events
        self.previous_gaze = None

    def turn(self, infant: dict) -> dict:
        words = self.mind.words
        increased = words.n_events > self.bindings
        # The gate pairs speech heard now with attention on the preceding turn.
        target = self.previous_gaze if increased else None
        self.previous_gaze = infant["gaze"]
        self.bindings = words.n_events
        heard = infant["heard"]
        return {
            "bindings": self.bindings, "new_binding": increased, "binding_target": target,
            "gate_log": dict(words.gate_log),
            "grounded_shape": decode_grounded(self.mind, self.world, "shape", top=12),
            "grounded_colour": decode_grounded(self.mind, self.world, "colour", top=12),
            "segmented": words.words_in(heard)[:12] if heard else [],
        }
