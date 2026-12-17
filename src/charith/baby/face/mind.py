"""Persistence and evaluator-only projections of the two existing learners."""
from __future__ import annotations

from pathlib import Path

from ..language.checkpoint import load_mind as _load, new_mind, save_mind as _save  # noqa: F401
from ..language.stageb import decode_grounded
from ..language.words import InfantMind
from ..nursery.world import Nursery


def save_mind(path: Path, mind: InfantMind, code_seed: int, git_commit: str | None,
              sessions: list | None = None, parent: str | None = None,
              perception: dict | None = None) -> None:
    """The face's own rolling checkpoint (overwritten as play goes on, by design). It is a
    copy: a checkpoint the face started from is never written to."""
    _save(path, mind, code_seed=code_seed, git_commit=git_commit, sessions=sessions or [],
          note="face rolling checkpoint", parent=parent, perception=perception,
          overwrite=True)


def load_mind(path: Path, code_seed: int) -> InfantMind:
    return _load(path, code_seed)[0]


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
