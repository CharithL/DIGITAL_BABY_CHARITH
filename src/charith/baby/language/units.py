"""What CHARITH's ear delivers: letters, or syllable-like units.

Infants segment speech into syllables before they find words: the syllable is carried by the
acoustics (a loud, voiced nucleus between quieter consonants), not learned from words. The nursery
has no audio yet (Stage 0 S8 is not built), so ``syllabify`` is a stand-in for that front end,
working on the letter stream:

* a run of vowel letters (a e i o u, and y after a consonant) is one nucleus, standing for a
  sonority peak;
* between two nuclei, one consonant goes to the next syllable (CV is the preferred syllable in
  every language); with two or more, the first closes the syllable before and the rest open the
  next. No word knowledge and no English onset list is used.

It belongs to the ear, like the womb filter in Stage 0, not to the learner, which stays
unit-agnostic. Like real speech, it can merge across a word edge ("lookat" -> "loo kat"); the
evaluator reports how many true word boundaries fall on a syllable edge at all (the ceiling).
"""
from __future__ import annotations

VOWELS = set("aeiou")


def _is_vowel(s: str, i: int) -> bool:
    c = s[i]
    if c in VOWELS:
        return True
    return c == "y" and i > 0 and s[i - 1] not in VOWELS and s[i - 1] != "'"


def syllabify(letters: list[str] | str) -> list[str]:
    s = "".join(letters)
    if not s:
        return []
    nuc = [_is_vowel(s, i) for i in range(len(s))]
    runs, i = [], 0  # (start, end) of each nucleus
    while i < len(s):
        if nuc[i]:
            j = i
            while j < len(s) and nuc[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    if not runs:
        return [s]
    cuts = []
    for (a0, a1), (b0, b1) in zip(runs, runs[1:]):
        n_cons = b0 - a1
        cuts.append(b0 - 1 if n_cons == 1 else a1 + 1 if n_cons >= 2 else b0)
    out, start = [], 0
    for c in cuts:
        out.append(s[start:c])
        start = c
    out.append(s[start:])
    return [u for u in out if u]


def to_units(letters: list[str], kind: str) -> list[str]:
    if kind == "letters":
        return list(letters)
    if kind == "syllables":
        return syllabify(letters)
    raise ValueError(f"unknown unit kind {kind!r}")
