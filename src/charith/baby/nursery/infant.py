"""CHARITH in the nursery, before any language learning.

This is the infant's built-in side only: the core attention biases, simple hand actions and
babble. It knows no words. What it hears arrives as a stream of letters (with no spaces unless
``hear_word_boundaries`` is on) and is passed to the language learners, which Stage A and Stage B
will plug in through ``Learner``. The caregiver's LLM output never reaches CHARITH except as that
stream of speech sounds and as what the caregiver visibly does in the world.

Attention is a softmax over salience. Each salience term is one core bias with its own flag:

* motion: a thing that just moved;
* novelty: a thing not yet looked at much, which habituates while looked at and recovers slowly;
* cue: a thing the caregiver shows or points at;
* speech: the caregiver's face, when the caregiver has just spoken (the preference for speech).

Holding a thing and staying on the current target (inertia) are always on. Gaze is the attended
target, and gaze is the only part of attention the caregiver can see.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

FACE = "face"  # the caregiver's face, an attention target alongside the object slots


class Learner(Protocol):
    def observe(self, t: int, percept: list[dict], heard: str, own: dict) -> None: ...


@dataclass
class InfantTurn:
    gaze: Any                 # object slot (int) or FACE
    attention: dict           # target -> probability (all targets this turn)
    action: str
    action_target: Any        # slot or None
    vocalisation: str | None
    heard: str                # what the infant heard at the start of this turn


def hear(utterance: str | None, word_boundaries: bool) -> str:
    """Turn caregiver text into the letter stream CHARITH receives."""
    if not utterance:
        return ""
    s = re.sub(r"[^a-z' ]+", " ", utterance.lower())
    s = re.sub(r"\s+", " ", s).strip()
    return s if word_boundaries else s.replace(" ", "")


class Infant:
    def __init__(self, cfg: dict, rng: np.random.Generator, learners: list[Learner] | None = None):
        self.flags = cfg["flags"]
        self.p = cfg["infant"]
        self.a = cfg["infant"]["attention"]
        self.rng = rng
        self.novelty: dict[Any, float] = {}
        self.current: Any = None
        self.learners = list(learners or [])

    def _salience(self, percept: list[dict], caregiver_spoke: bool) -> dict[Any, float]:
        f, a = self.flags, self.a
        sal: dict[Any, float] = {}
        for p in percept:
            s = p["slot"]
            nov = self.novelty.setdefault(s, 1.0)
            v = 0.0
            if f["attention_motion"] and p["moved"]:
                v += a["w_motion"]
            if f["attention_novelty"]:
                v += a["w_novelty"] * nov
            if f["attention_cue"] and p["cued"]:
                v += a["w_cue"]
            if p["held"]:
                v += a["w_held"]
            sal[s] = v
        face = 0.0
        if f["attention_speech"] and caregiver_spoke and f["caregiver"]:
            face += a["w_speech"]
        sal[FACE] = face
        if self.current in sal:
            sal[self.current] += a["inertia"]
        return sal

    def step(self, t: int, percept: list[dict], heard: str, caregiver_spoke: bool) -> InfantTurn:
        sal = self._salience(percept, caregiver_spoke)
        keys = list(sal)
        v = np.array([sal[k] for k in keys]) / self.a["temperature"]
        prob = np.exp(v - v.max())
        prob /= prob.sum()
        gaze = keys[int(self.rng.choice(len(keys), p=prob))]
        self.current = gaze
        for s in self.novelty:   # habituate to what is looked at, recover the rest
            if s == gaze:
                self.novelty[s] = max(0.0, self.novelty[s] - self.a["habituation"])
            else:
                self.novelty[s] = min(1.0, self.novelty[s] + self.a["recovery"])

        action, target = "none", None
        by_slot = {p["slot"]: p for p in percept}
        if self.flags["infant_actions"] and self.rng.random() < self.p["p_act"]:
            holding = next((p for p in percept if p["held"]), None)
            g = by_slot.get(gaze)
            if holding is not None:
                action = "drop" if self.rng.random() < 0.5 else "shake"
                target = gaze if action == "drop" and g is not None and gaze != holding["slot"] else None
            elif g is not None and g["reachable"]:
                action = "reach" if self.rng.random() < 0.75 else "push"
                target = gaze
        voc = None
        if self.flags["babble"] and self.rng.random() < self.p["p_babble"]:
            syl = self.p["syllables"][int(self.rng.integers(len(self.p["syllables"])))]
            voc = syl * int(self.rng.integers(1, 3))
        turn = InfantTurn(gaze, {k: float(round(pp, 4)) for k, pp in zip(keys, prob)},
                          action, target, voc, heard)
        own = {"gaze": gaze, "dominance": float(prob[keys.index(gaze)]), "action": action,
               "target": target, "vocalisation": voc}
        for lr in self.learners:
            lr.observe(t, percept, heard, own)
        return turn
