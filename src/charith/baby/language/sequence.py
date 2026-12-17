"""CHARITH's sequence learner: Stage A, statistics before meaning.

It hears speech as a stream of units (letters in the nursery, since there is no audio front end
yet; syllables in the Saffran test) and learns, from counts alone:

* how predictably each unit follows the units before it, and precedes the units after it;
* where word boundaries fall: where what comes next becomes unpredictable;
* a lexicon of the chunks that its own segmentation keeps producing;
* which chunks behave like function words: frequent, short, and found next to many different
  neighbours.

Nothing here is pretrained or given: no word list, no embeddings, no spaces. It is the procedural
learner the design says continues through every later stage, so it is never re-created.

Components, each with a flag in ``configs/stageA/default.yaml``:

* ``cue_forward``: forward branching entropy (Harris's successor variety, Tanaka-Ishii's entropy):
  how uncertain the next unit is after the last k units. It rises at word ends.
* ``cue_backward``: the same, read right to left: how uncertain the previous unit is before the
  next k units. It rises at word starts.
* ``utterance_edges``: pauses between utterances enter the statistics as an edge symbol, so a
  pause counts as a boundary. Off, the counts run every utterance together into one unbroken
  stream (pauses are still noticed for ``known_words``).
* ``known_words``: chunks that are already in the lexicon pull boundaries to their edges
  (infants use known words, such as their name, to find new ones).
* ``fw_context_diversity``: function-word ranking uses neighbour diversity, not frequency alone.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Hashable, Iterable, Sequence

EDGE = "#"  # utterance edge (a pause); never a unit of speech itself


class SequenceLearner:
    def __init__(self, cfg: dict):
        self.flags = cfg["flags"]
        self.p = cfg["params"]
        self.max_order = int(self.p["max_order"])
        self.fwd: dict[tuple, Counter] = defaultdict(Counter)
        self.bwd: dict[tuple, Counter] = defaultdict(Counter)
        self.lexicon: Counter = Counter()
        self.left: dict[tuple, Counter] = defaultdict(Counter)    # chunk -> preceding chunks
        self.right: dict[tuple, Counter] = defaultdict(Counter)   # chunk -> following chunks
        self.units_heard = 0
        self.utterances_heard = 0
        self._stream_tail: list = []   # with utterance_edges off, the stream carries over
        self.isolated: Counter = Counter()  # whole utterances, e.g. "ball!" said on its own

    # ------------------------------------------------------------------ learning
    def _framed(self, units: Sequence[Hashable]) -> list:
        if self.flags["utterance_edges"]:
            return [EDGE, *units, EDGE]
        return list(units)

    def learn(self, units: Sequence[Hashable], stream: bool = False) -> None:
        """Count transitions in one utterance, then update the lexicon.

        ``stream=True`` marks a piece of an unbroken stream (no pause around it, as in the Saffran
        test), so it is never taken as a word heard on its own."""
        if not units:
            return
        seq = self._framed(units)
        if not self.flags["utterance_edges"]:
            seq = self._stream_tail + seq
        k = self.max_order
        for i in range(1, len(seq)):
            for n in range(1, k + 1):
                if i - n < 0:
                    break
                self.fwd[tuple(seq[i - n:i])][seq[i]] += 1
        for i in range(len(seq) - 1):
            for n in range(1, k + 1):
                if i + 1 + n > len(seq):
                    break
                self.bwd[tuple(seq[i + 1:i + 1 + n])][seq[i]] += 1
        if not self.flags["utterance_edges"]:
            self._stream_tail = seq[-k:]
        if not stream:
            self.isolated[tuple(units)] += 1
        self.units_heard += len(units)
        self.utterances_heard += 1
        chunks = self.segment(units)
        for c in chunks:
            self.lexicon[c] += 1
        for a, b in zip(chunks, chunks[1:]):
            self.right[a][b] += 1
            self.left[b][a] += 1
        if self.flags["utterance_edges"] and chunks:
            self.left[chunks[0]][(EDGE,)] += 1
            self.right[chunks[-1]][(EDGE,)] += 1

    # ------------------------------------------------------------------ boundary cues
    @staticmethod
    def _entropy(c: Counter) -> float:
        tot = sum(c.values())
        if tot == 0:
            return 0.0
        return -sum(v / tot * math.log2(v / tot) for v in c.values())

    def _branching(self, table: dict, ctx: tuple) -> float | None:
        c = table.get(ctx)
        if not c or sum(c.values()) < self.p["min_count"]:
            return None
        return self._entropy(c)

    def gap_scores(self, units: Sequence[Hashable]) -> list[float]:
        """Boundary score for each gap between units (len(units) - 1 values).

        For each order k, the score at gap i is the *increase* in branching entropy at that gap
        over the gap before (forward) or after (backward), so that a word edge shows up as a rise
        in uncertainty whatever the overall level."""
        seq = self._framed(units)
        off = 1 if self.flags["utterance_edges"] else 0
        n_gaps = len(units) - 1
        scores = [0.0] * max(n_gaps, 0)
        self._f = [0.0] * max(n_gaps, 0)
        self._b = [0.0] * max(n_gaps, 0)
        if n_gaps <= 0:
            return scores
        for k in range(1, self.max_order + 1):
            if self.flags["cue_forward"]:
                hf = []   # entropy of what follows the k units ending at each position
                for j in range(len(seq)):
                    hf.append(self._branching(self.fwd, tuple(seq[max(0, j - k + 1):j + 1]))
                              if j - k + 1 >= 0 else None)
                for g in range(n_gaps):
                    j = g + off  # unit index (in seq) left of gap g
                    a, b = hf[j], hf[j - 1] if j >= 1 else None
                    if a is not None and b is not None:
                        scores[g] += a - b
                        self._f[g] += a - b
            if self.flags["cue_backward"]:
                hb = []   # entropy of what precedes the k units starting at each position
                for j in range(len(seq)):
                    hb.append(self._branching(self.bwd, tuple(seq[j:j + k]))
                              if j + k <= len(seq) else None)
                for g in range(n_gaps):
                    j = g + off + 1  # unit index right of gap g
                    a, b = hb[j], hb[j + 1] if j + 1 < len(seq) else None
                    if a is not None and b is not None:
                        scores[g] += a - b
                        self._b[g] += a - b
        self._known_inside: set[int] = set()
        self._known_edges = self._known_word_edges(units) if self.flags["known_words"] else set()
        return scores

    def _known_word_edges(self, units: Sequence[Hashable]) -> set[int]:
        """Gaps at the edges of known words found inside the utterance (longest match first).

        A word is known once it has been heard on its own as a whole utterance ``known_min_count``
        times ("ball!", "peekaboo!"): a boundary signal that needs no statistics, so its edges are
        cut outright (subtraction of a known word, as infants do with their own name). Chunks only
        produced by CHARITH's own segmentation are not trusted this way: in a first version they
        locked in fragments such as "ck" and lowered boundary F1."""
        min_n = int(self.p["known_min_count"])
        lo, hi = int(self.p["known_min_len"]), int(self.p["known_max_len"])
        L, edges, i = len(units), set(), 0
        while i < L:
            hit = 0
            for j in range(min(L, i + hi), i + lo - 1, -1):
                if j - i < L and self.isolated.get(tuple(units[i:j]), 0) >= min_n:
                    hit = j
                    break
            if hit:
                self._known_inside.update(range(i, hit - 1))
                if i > 0:
                    edges.add(i - 1)
                if hit < L:
                    edges.add(hit - 1)
                i = hit
            else:
                i += 1
        return edges

    def segment(self, units: Sequence[Hashable]) -> list[tuple]:
        """Cut where the boundary score peaks (a local maximum) above the threshold."""
        units = list(units)
        if len(units) <= 1:
            return [tuple(units)] if units else []
        s = self.gap_scores(units)
        if (self.flags["known_words"] and self.flags["known_words_whole"]
                and int(self.p["known_min_len"]) <= len(units) <= int(self.p["known_max_len"])
                and self.isolated.get(tuple(units), 0) >= int(self.p["known_min_count"])):
            return [tuple(units)]   # the whole utterance is a known word ("blue!")
        thr = float(self.p["threshold"])
        cuts = []
        for g, v in enumerate(s):
            left = s[g - 1] if g > 0 else -math.inf
            right = s[g + 1] if g + 1 < len(s) else -math.inf
            agree = True
            if self.flags["cue_forward"] and self.flags["cue_backward"] and self.p["require_agreement"]:
                agree = self._f[g] > 0 and self._b[g] > 0
            if self.flags["known_words_whole"] and g in self._known_inside:
                continue   # a known word is heard whole: no cut inside it
            if (v > thr and v >= left and v >= right and agree) or g in self._known_edges:
                cuts.append(g + 1)
        out, start = [], 0
        for c in cuts:
            out.append(tuple(units[start:c]))
            start = c
        out.append(tuple(units[start:]))
        return out

    # ------------------------------------------------------------------ readouts
    def familiarity(self, item: Sequence[Hashable]) -> float:
        """Mean forward transitional probability inside an item (Saffran-style test score)."""
        item = list(item)
        tps = []
        for i in range(1, len(item)):
            c = self.fwd.get((item[i - 1],))
            tot = sum(c.values()) if c else 0
            tps.append(c[item[i]] / tot if tot else 0.0)
        return sum(tps) / len(tps) if tps else 0.0

    def words(self, top: int | None = None, min_count: int = 2) -> list[tuple[tuple, int]]:
        items = [(w, n) for w, n in self.lexicon.most_common() if n >= min_count]
        return items[:top] if top else items

    def function_word_ranking(self, top: int = 20, min_count: int = 5) -> list[tuple[tuple, float]]:
        """Rank lexicon chunks by how function-word-like they are.

        Log frequency, times (if ``fw_context_diversity``) the entropy of the chunks
        seen on each side: function words occur with many different neighbours, while frequent
        content words in a small world sit in a few fixed frames."""
        out = []
        for w, n in self.lexicon.items():
            if n < min_count:
                continue
            score = math.log(n)
            if self.flags["fw_context_diversity"]:
                score *= 1.0 + self._entropy(self.left[w]) + self._entropy(self.right[w])
            out.append((w, round(score, 4)))
        out.sort(key=lambda x: -x[1])
        return out[:top]

    def state(self) -> dict:
        return {"units_heard": self.units_heard, "utterances_heard": self.utterances_heard,
                "contexts": len(self.fwd), "lexicon_types": len(self.lexicon)}


def letters(text: str) -> list[str]:
    """The nursery's letter stream as units (spaces already removed by the infant's ear)."""
    return [c for c in text if c != " "]


def learn_all(learner: SequenceLearner, utterances: Iterable[Sequence[Hashable]]) -> None:
    for u in utterances:
        learner.learn(u)
