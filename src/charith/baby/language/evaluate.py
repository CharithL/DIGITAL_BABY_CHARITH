"""Stage A evaluation. The evaluator may read the truth (word boundaries); the learner never does.

* ``load_corpus``: caregiver utterances from nursery ``steps.jsonl`` logs, turned into exactly what
  CHARITH heard (``infant.hear``) plus the gold words, which only the evaluator sees.
* ``run_prequential``: segment each utterance *before* learning from it, so every score is on
  speech the learner had not yet counted; a learning curve comes out by blocks.
* ``boundary_scores``: boundary precision, recall, F1 and token F1 (Brent 1999 style).
* ``saffran_test``: the Saffran, Aslin & Newport (1996) benchmark: four trisyllabic words in an
  unbroken syllable stream; words must score as more familiar than part-words.
* ``FUNCTION_WORDS``: an evaluator-only closed-class list, used to score the function-word ranking.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable

from ..nursery.infant import hear
from .sequence import SequenceLearner, letters
from .units import to_units

FUNCTION_WORDS = frozenset("""
the a an this that these those you your i me my it its he she we they him her them our
is are was were be am do does did can will has have had in on at to of up down off out into
with for from by and or but so if what where who which how there here that's it's what's
where's let's don't can't isn't you're i'm not
""".split())


def load_corpus(paths: Iterable[str | Path]) -> list[dict]:
    """One entry per caregiver utterance: heard units and gold words."""
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                utt = json.loads(line)["caregiver"].get("utterance")
                if not utt:
                    continue
                gold = hear(utt, True).split()
                if gold:
                    out.append({"units": letters(hear(utt, False)), "gold": gold, "source": str(p)})
    return out


def _bounds(words: list) -> set[int]:
    pos, out = 0, set()
    for w in words[:-1]:
        pos += len(w)
        out.add(pos)
    return out


def _spans(words: list) -> set[tuple[int, int]]:
    pos, out = 0, set()
    for w in words:
        out.add((pos, pos + len(w)))
        pos += len(w)
    return out


def boundary_scores(pred: list[list], gold: list[list]) -> dict:
    tp = fp = fn = 0
    ttp = tfp = tfn = 0
    for p, g in zip(pred, gold):
        bp, bg = _bounds(p), _bounds(g)
        tp += len(bp & bg)
        fp += len(bp - bg)
        fn += len(bg - bp)
        sp, sg = _spans(p), _spans(g)
        ttp += len(sp & sg)
        tfp += len(sp - sg)
        tfn += len(sg - sp)
    f = lambda a, b, c: (2 * a / (2 * a + b + c)) if a else 0.0
    return {"boundary_precision": round(tp / (tp + fp), 3) if tp + fp else 0.0,
            "boundary_recall": round(tp / (tp + fn), 3) if tp + fn else 0.0,
            "boundary_f1": round(f(tp, fp, fn), 3),
            "token_f1": round(f(ttp, tfp, tfn), 3)}


def unit_ceiling(corpus: list[dict], kind: str) -> float:
    """Share of true word boundaries that fall on a unit edge (the most recall can reach)."""
    hit = tot = 0
    for c in corpus:
        edges, pos = set(), 0
        for u in to_units(c["units"], kind)[:-1]:
            pos += len(u)
            edges.add(pos)
        g = _bounds(c["gold"])
        hit += len(g & edges)
        tot += len(g)
    return round(hit / tot, 3) if tot else 1.0


def run_prequential(learner: SequenceLearner, corpus: list[dict], blocks: int = 5) -> dict:
    kind = learner.p.get("units", "letters")
    preds, golds = [], []
    for item in corpus:
        units = to_units(item["units"], kind)
        preds.append(["".join(c) for c in learner.segment(units)])
        golds.append(item["gold"])
        learner.learn(units)
    n = len(corpus)
    curve = []
    for b in range(blocks):
        lo, hi = b * n // blocks, (b + 1) * n // blocks
        if hi > lo:
            curve.append({"block": b + 1, "utterances": hi - lo,
                          **boundary_scores(preds[lo:hi], golds[lo:hi])})
    last = curve[-1] if curve else {}
    lex = ["".join(w) for w, _ in learner.words(min_count=3)]
    gold_types = {w for g in golds for w in g}
    fw = function_word_score(learner)
    return {"utterances": n, "units": kind, "unit_boundary_ceiling": unit_ceiling(corpus, kind),
            "overall": boundary_scores(preds, golds), "final_block": last,
            "curve": curve, "lexicon_size": len(lex),
            "lexicon_precision": round(sum(w in gold_types for w in lex) / len(lex), 3) if lex else 0.0,
            "top_words": ["".join(w) for w, _ in learner.words(top=20)],
            **fw, "examples": [" ".join(p) for p in preds[-8:]]}


def function_word_score(learner: SequenceLearner, k: int = 10) -> dict:
    rank = ["".join(w) for w, _ in learner.function_word_ranking(top=k)]
    hits = [w for w in rank if w in FUNCTION_WORDS]
    return {"function_word_top": rank, "function_word_precision_at_k": round(len(hits) / k, 3)}


def baselines(corpus: list[dict], seed: int = 0) -> dict:
    """Chance and trivial segmenters on the same corpus."""
    rng = random.Random(seed)
    gold = [c["gold"] for c in corpus]
    whole = [["".join(c["units"])] for c in corpus]
    n_b = sum(len(g) - 1 for g in gold)
    n_gaps = sum(max(len(c["units"]) - 1, 0) for c in corpus)
    rate = n_b / n_gaps if n_gaps else 0
    rand = []
    for c in corpus:
        u, out, start = c["units"], [], 0
        for i in range(1, len(u)):
            if rng.random() < rate:
                out.append("".join(u[start:i]))
                start = i
        out.append("".join(u[start:]))
        rand.append(out)
    return {"utterance_as_word": boundary_scores(whole, gold),
            "random_at_true_rate": boundary_scores(rand, gold)}


# ---------------------------------------------------------------------- Saffran et al. 1996
SAFFRAN_WORDS = (("tu", "pi", "ro"), ("go", "la", "bu"), ("bi", "da", "ku"), ("pa", "do", "ti"))


def saffran_stream(reps: int = 45, seed: int = 0) -> list[str]:
    """Words in random order, no word twice in a row, no pauses: a syllable stream."""
    rng = random.Random(seed)
    order, last = [], None
    for _ in range(reps * len(SAFFRAN_WORDS)):
        w = rng.choice([w for w in SAFFRAN_WORDS if w is not last])
        order.append(w)
        last = w
    return [s for w in order for s in w]


def saffran_test(cfg: dict, reps: int = 45, seed: int = 0) -> dict:
    """Train on the unbroken stream, then compare words with part-words (a word's last syllable
    plus the next word's first two, which also occur in the stream)."""
    c = {**cfg, "flags": {**cfg["flags"], "utterance_edges": False}}
    lr = SequenceLearner(c)
    stream = saffran_stream(reps, seed)
    chunk = 30  # hear it in pieces, as an online learner would
    for i in range(0, len(stream), chunk):
        lr.learn(stream[i:i + chunk], stream=True)
    words = [list(w) for w in SAFFRAN_WORDS]
    parts = [[a[2], b[0], b[1]] for a in SAFFRAN_WORDS for b in SAFFRAN_WORDS if a is not b]
    fw = [lr.familiarity(w) for w in words]
    fp = [lr.familiarity(p) for p in parts]
    seg = lr.segment(stream[-60:])
    found = {w for w, _ in lr.words(top=4)}
    return {"word_familiarity": round(sum(fw) / len(fw), 3),
            "partword_familiarity": round(sum(fp) / len(fp), 3),
            "words_beat_partwords": min(fw) > max(fp),
            "top4_lexicon_are_the_words": found == set(SAFFRAN_WORDS),
            "top_lexicon": ["".join(w) for w, _ in lr.words(top=6)],
            "segmentation_sample": " ".join("".join(s) for s in seg)}
