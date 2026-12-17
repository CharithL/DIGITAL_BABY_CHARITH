"""Stage B: first words, learned only through the attention gate.

CHARITH's lexicon (declarative memory) binds word forms, which are chunks its Stage A segmenter
cuts from what it hears, to the perceptual features of things, which are shape and colour codes
from its core object system. A binding is stored only on turns that pass the gate. All three
parts are judged from what CHARITH itself perceives, never from the log's truth:

1. ``gate_dominance``: last turn, one thing dominated CHARITH's attention (p >= ``min_dominance``);
2. ``gate_joint``: the caregiver was visibly looking at that same thing when it spoke;
3. ``gate_contingent``: the exchange followed CHARITH's lead. Either CHARITH had acted on the
   thing, or it was attending to the thing before the caregiver cued it (the caregiver
   followed in, rather than redirected).

Timing: speech heard at turn t was said at the end of turn t-1, while the caregiver looked at
what it looked at then. So the gate pairs this turn's sound with last turn's attention and the
caregiver gaze CHARITH sees now.

``word_learning: false`` switches the learner off. With ``gate: false`` every heard utterance is
bound to whatever CHARITH looked at last, the ungated control.

The readouts are ``meaning(word)``, a distribution over shape and colour codes, and
``comprehend(units, percept)``, which hears a word and picks a thing. Neither uses names.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from .sequence import SequenceLearner, letters
from .units import to_units

FACE = "face"


class WordLearner:
    def __init__(self, cfg: dict, segmenter: SequenceLearner):
        self.f = cfg["flags"]
        self.p = cfg["params"]
        self.seg = segmenter
        self.assoc: dict[str, Counter] = defaultdict(Counter)   # word -> feature counts
        self.n_bound: Counter = Counter()                       # gated bindings per word
        self.feat_base: Counter = Counter()                     # feature counts over all bindings
        self.n_events = 0
        self.gate_log: Counter = Counter()
        self._prev_own: dict | None = None
        self._prev_percept: list[dict] | None = None
        self._prev_prev_percept: list[dict] | None = None

    # ------------------------------------------------------------------ the gate
    def _gate(self, percept: list[dict]) -> dict | None:
        """The thing CHARITH attended last turn, if this turn's speech passes the gate."""
        own, before = self._prev_own, self._prev_percept
        if own is None or before is None or own["gaze"] == FACE:
            self.gate_log["no_object_attended"] += 1
            return None
        slot = own["gaze"]
        thing = next((d for d in before if d["slot"] == slot), None)
        if thing is None:
            return None
        if not self.f["gate"]:
            return thing
        if self.f["gate_dominance"] and own["dominance"] < self.p["min_dominance"]:
            self.gate_log["not_dominant"] += 1
            return None
        if self.f["gate_joint"]:
            now = next((d for d in percept if d["slot"] == slot), None)
            if now is None or not now["caregiver_looks"]:
                self.gate_log["not_joint"] += 1
                return None
        if self.f["gate_contingent"]:
            acted = own["target"] == slot or (own["action"] == "shake" and thing["held"])
            earlier = self._prev_prev_percept or []
            was_cued = any(d["slot"] == slot and d["cued"] for d in earlier)
            if not acted and was_cued:
                self.gate_log["caregiver_led"] += 1
                return None
        self.gate_log["passed"] += 1
        return thing

    def words_in(self, heard: str) -> list[str]:
        units = to_units(letters(heard), self.seg.p.get("units", "letters"))
        return ["".join(c) for c in self.seg.segment(units)]

    def observe(self, t: int, percept: list[dict], heard: str, own: dict) -> None:
        if self.f["word_learning"] and heard:
            thing = self._gate(percept)
            if thing is not None:
                feats = [("shape", thing["shape"]), ("colour", thing["colour"])]
                for w in set(self.words_in(heard)):
                    self.n_bound[w] += 1
                    for ft in feats:
                        self.assoc[w][ft] += 1
                for ft in feats:
                    self.feat_base[ft] += 1
                self.n_events += 1
        self._prev_prev_percept = self._prev_percept
        self._prev_percept = percept
        self._prev_own = own

    # ------------------------------------------------------------------ readouts
    def meaning(self, word: str, kind: str = "shape") -> dict:
        """P(feature | word) against the base rate, for one feature kind."""
        c = self.assoc.get(word)
        n = self.n_bound.get(word, 0)
        if not c or n == 0:
            return {}
        base_tot = sum(v for (k, _), v in self.feat_base.items() if k == kind) or 1
        out = {}
        for (k, code), v in c.items():
            if k == kind:
                p = v / n
                b = self.feat_base[(k, code)] / base_tot
                out[code] = {"p": round(p, 3), "lift": round(p / b if b else 0.0, 3)}
        return out

    def grounded(self, kind: str = "shape") -> list[dict]:
        """Words whose best feature clearly beats its base rate, strongest first."""
        rows = []
        for w, n in self.n_bound.items():
            if n < self.p["min_bindings"]:
                continue
            m = self.meaning(w, kind)
            if not m:
                continue
            code, v = max(m.items(), key=lambda kv: kv[1]["p"])
            if v["lift"] >= self.p["min_lift"]:
                rows.append({"word": w, "code": code, "p": v["p"], "lift": v["lift"], "n": n,
                             "score": round(v["p"] * math.log(1 + n) * v["lift"], 3)})
        rows.sort(key=lambda r: -r["score"])
        return rows

    def comprehend(self, heard: str, percept: list[dict], kind: str = "shape") -> int | None:
        """Hear a word, look at the thing it means: the slot with the best summed evidence."""
        words = self.words_in(heard)
        best, best_s = None, 0.0
        for d in percept:
            s = 0.0
            for w in words:
                m = self.meaning(w, kind)
                if d[kind] in m and m[d[kind]]["lift"] > 1.0:
                    s += math.log(m[d[kind]]["lift"]) * math.log(1 + self.n_bound[w])
            if s > best_s:
                best, best_s = d["slot"], s
        return best


class InfantMind:
    """Both learners as one nursery ``Learner``: Stage A hears, Stage B binds."""

    def __init__(self, seq: SequenceLearner, words: WordLearner):
        self.seq, self.words = seq, words

    def observe(self, t: int, percept: list[dict], heard: str, own: dict) -> None:
        if heard:
            self.seq.learn(to_units(letters(heard), self.seq.p.get("units", "letters")))
        self.words.observe(t, percept, heard, own)
