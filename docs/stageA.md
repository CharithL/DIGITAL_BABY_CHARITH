# Stage A: statistics before meaning

CHARITH's sequence learner (`src/charith/baby/language/sequence.py`) hears caregiver speech the
way the nursery delivers it: a stream of letters with no spaces. From counts alone, it learns
where words begin and end, builds a lexicon from its own segmentation, and ranks which chunks
behave like function words. It has no word list, no embeddings and no spaces, and nothing is
pretrained. The gold words are read only by the evaluator (`evaluate.py`).

This is the learner the design says continues through every later stage. It attaches to the
nursery live through `HearingLearner` (`hook.py`), a nursery `Learner` that receives only the
heard letter stream.

## How it works

* **Counts:** for contexts of 1 to 3 units, how often each unit follows (forward) and precedes
  (backward) each context.
* **Boundary cue:** branching entropy (Harris 1955; Tanaka-Ishii 2005). At a word end, what comes
  next becomes unpredictable, so forward entropy rises; read right to left, backward entropy rises
  at a word start. A gap is cut where the summed rise is a local peak and, with both cues on, where
  both rise.
* **Known words:** a chunk heard on its own as a whole utterance at least twice ("ball!",
  "peekaboo!") is known, and its edges are cut wherever it turns up. Infants use known words, such
  as their own name, the same way. In an earlier version, chunks known only from CHARITH's own
  segmentation locked in fragments such as "ck" and lowered F1, so they are not trusted this way.
* **Function words:** lexicon chunks are ranked by log frequency × (1 + the entropy of their left
  and right neighbours). Function words are frequent and appear beside many different words.

## Evaluation

The evaluation is prequential: each utterance is segmented before the learner counts it, so every
score is on unseen speech. Boundary precision, recall and F1, and token F1, follow Brent (1999).
Function words are scored as precision at 10 against a closed-class list that only the evaluator
uses.

**Saffran, Aslin & Newport (1996).** Four trisyllabic words (tupiro, golabu, bidaku, padoti) are
played as an unbroken syllable stream, 45 times each. Words are more familiar than part-words
(mean transitional probability 1.00 against 0.67), and the top 4 lexicon entries are exactly the
4 words. **Pass.**

**Scripted nursery speech.** Eight sessions of 300 turns, seeds 1 to 8, giving 1,692 utterances:

| Condition | Boundary P | Boundary R | Boundary F1 | Token F1 | Function words P@10 |
|---|---|---|---|---|---|
| Full (defaults) | 0.69 | 0.65 | **0.67** | **0.47** | 0.2 |
| `cue_forward` off | | | 0.61 | 0.33 | 0.1 |
| `cue_backward` off | | | 0.55 | 0.25 | 0.2 |
| `known_words` off | 0.69 | 0.61 | 0.65 | 0.46 | 0.2 |
| `utterance_edges` on | | | 0.61 | 0.38 | 0.1 |
| `fw_context_diversity` off | | | 0.67 | 0.47 | 0.2 |
| Random cuts at the true rate | 0.22 | 0.22 | 0.22 | 0.08 | – |
| Each utterance as one word | – | 0 | 0 | 0.07 | – |

Sample output: `lookthe duck`, `lookthe blo ck`, `ball`, `shake shake shake the duck`.

### What earns its place, and what doesn't yet

* **Both entropy cues earn their place.** Turning either off costs 0.06 to 0.12 boundary F1.
* **Known words** add recall: 0.61 rises to 0.65, for +0.02 F1. The gain is small.
* **`utterance_edges`** (pauses as an edge symbol in the counts) **lowered** F1 from 0.67 to
  0.61, so it is off by default and a test pins that finding. Pauses still feed `known_words`.
* **Function words are not shown yet.** "the" ranks first, but precision at 10 is only 0.2, with
  or without context diversity. The scripted parent uses very few function words, and the lexicon
  still holds letter fragments ("ck", "blo", "lo"). This needs the richer qwen3:14b corpus, and
  probably syllable-like units.
* Letters are a hard unit. Infants segment syllables, and this nursery has no audio front end yet
  (Stage 0 S8 is not built). Letter-level results in the literature are of a similar order.
* The default threshold (0, local peak) was not tuned on the gold data. Raising it to 3 gives
  F1 0.66 with edges on; that sensitivity check is the only one that was run.

## Running it

```bash
python scripts/stageA_run.py --live 8 --steps 300 --ablations
python scripts/stageA_run.py --corpus "runs/nursery/qwen3-14b_*/steps.jsonl" --ablations
```

Results are written to `runs/stageA/latest/stageA_results.json`.
