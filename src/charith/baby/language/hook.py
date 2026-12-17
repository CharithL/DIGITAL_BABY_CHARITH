"""Attach the sequence learner to the nursery: it learns from what CHARITH hears, live."""
from __future__ import annotations

from .sequence import SequenceLearner, letters
from .units import to_units


class HearingLearner:
    """A nursery ``Learner``: feeds each heard utterance (a letter stream) to the sequence learner.

    It sees nothing else: not the caregiver's text with spaces, not its focus, not object names."""

    def __init__(self, learner: SequenceLearner):
        self.learner = learner

    def observe(self, t: int, percept: list[dict], heard: str, own: dict) -> None:
        if heard:
            self.learner.learn(to_units(letters(heard), self.learner.p.get("units", "letters")))
