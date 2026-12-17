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

## qwen3:14b caregiver speech (5 live seeds, 500 utterances)

The run was on Charith's PC, at PR 4 head 8e8ad8f.

| Condition | Boundary P | Boundary R | Boundary F1 | Token F1 | Function words P@10 |
|---|---|---|---|---|---|
| Full (defaults) | 0.48 | 0.61 | **0.54** | 0.29 | 0.3 |
| `cue_forward` off | 0.32 | 0.59 | 0.42 | 0.13 | 0.2 |
| `cue_backward` off | 0.53 | 0.86 | **0.65** | 0.37 | 0.3 |
| `known_words` off | 0.48 | 0.61 | 0.54 | 0.29 | 0.3 |
| `utterance_edges` on | 0.49 | 0.59 | 0.54 | 0.29 | 0.3 |
| `fw_context_diversity` off | | | 0.54 | 0.29 | 0.4 |
| Random cuts at the true rate | 0.20 | 0.20 | 0.20 | 0.07 | – |

Learning curve, boundary F1 by block of 100 utterances: 0.46, 0.44, 0.58, 0.58, 0.60.

Samples: `you have the duck`, `lo ok at the duck`, `wha t's that`, `hello chari th`, `you saidbaba`.

**The two corpora disagree about which parts earn their place:**

* **`cue_forward`** earns its place on both corpora.
* **`cue_backward`** helps on the scripted corpus (it adds 0.12 F1) but **hurts** on qwen3 speech. Without it, F1 rises from 0.54 to 0.65 and recall from 0.61 to 0.86. The agreement rule (cut only where both cues rise) is the likely cause: it suppresses true cuts when the backward cue is weak.
* **`known_words`** has **no effect** on qwen3 speech. qwen3 seldom says a word on its own, so nothing counts as known.
* **`fw_context_diversity`** doesn't help on either corpus. Both function-word lists are dominated by letter fragments ("lo", "ok", "th", "ck"), because the most frequent word, "look", is split as "lo ok".
* "the" is glued onto nouns ("thecup", "theball"), because "look, the X!" makes the pair look like one unit.

No component was changed to fit these numbers, and both corpora are small and templated. Settling the cue design needs a decision made before the next run, and a held-out corpus.

## Declared before the held-out test (2026-12-16, Charith chose this route)

Written and committed before any run of the change below.

* **Change:** `params.require_agreement` becomes `false`. A gap is then cut wherever the summed
  forward and backward entropy rise is a local peak above 0, without needing both cues to rise.
  Nothing else changes.
* **Held-out speech:** new qwen3:14b nursery sessions, seeds 6 to 10, 100 turns each, at main
  3ee57ab with the default nursery config. These sessions have not been run before, and nothing
  was tuned on them.
* **Primary test:** on that held-out speech, boundary F1 with the change must be at least 0.03
  higher than with `require_agreement: true`. If it isn't, the change is rejected and the old
  default stays.
* **Non-regression check:** on the scripted corpus (seeds 1 to 8, 300 turns), boundary F1 with the
  change must not fall by more than 0.03 from 0.667.
* **Also reported, not used to decide:** token F1, the ablations on the held-out speech,
  function-word P@10, and whether `known_words` fires.

## Verdict on the declared test: rejected, old default stays

* **Held-out speech** (fresh qwen3:14b seeds 6 to 10, 500 utterances, run at cac5d30 with a clean
  tree): boundary F1 went from 0.447 to 0.576 and token F1 from 0.198 to 0.345. **Primary test
  passed** (+0.129, where +0.03 was needed). The gain came from recall (0.44 to 0.77), while
  precision stayed flat (0.45 to 0.46), so words were over-split: "cu p", "hel lo cha ri th".
* **Scripted corpus:** F1 went from 0.667 to 0.618. **Non-regression check failed** (a drop of
  0.049, where 0.03 was allowed).
* **Under the declared rules the change is rejected**, and `require_agreement` stays `true`.

Observed on the held-out speech but not declared, so these are leads, not findings:

* Dropping the backward cue altogether gave F1 0.605, better than either setting tested. On both
  LLM corpora the backward cue hurt, and on the scripted corpus it helped.
* With agreement off, `utterance_edges` on gave 0.631.
* `known_words` was again a no-op, and function-word P@10 was 0.2.
* "look" was still split as "lo ok" everywhere.
* The held-out speech was harder than seeds 1 to 5: 0.447 against 0.538 with the same settings.

## Declared before test 2: syllable-like units (2026-12-17, Charith chose this route)

Written and committed before running the change on any corpus. The unit tests use a small
scripted corpus only to check that the code runs; no scores from them were read.

* **Change:** `params.units` becomes `syllables`. CHARITH's ear groups the letter stream into
  syllable-like units (`language/units.py`: vowel-letter nuclei stand in for sonority peaks, and
  consonants are split between them with no word knowledge). Everything else stays at the
  current defaults, including `require_agreement: true` and `utterance_edges: false`.
* **Held-out speech:** new qwen3:14b nursery sessions, seeds 11 to 15, 100 turns each, at main
  79dbeb8. They have not been run before.
* **Primary test:** on that speech, boundary F1 (scored on letter positions, as before) must be
  at least 0.03 higher with syllables than with letters.
* **Non-regression check:** on the scripted corpus (seeds 1 to 8, 300 turns), boundary F1 with
  syllables must not fall by more than 0.03 from 0.667.
* **Both must hold for the change to be adopted.** Otherwise `units` stays `letters`.
* **Also reported, not used to decide:** token F1, the ceiling (the share of true boundaries on
  a syllable edge), the ablations, function-word P@10, and whether `known_words` fires.

## Verdict on test 2: rejected, `units` stays `letters`

| Corpus | Letters F1 | Syllables F1 | Syllable ceiling |
|---|---|---|---|
| Scripted (seeds 1 to 8) | 0.667 | **0.069** | 0.55 |
| Held-out qwen3:14b, seeds 11 to 15 (fresh, at 685a533, clean tree) | 0.590 | **0.032** | 0.58 |

Both declared tests fail by a wide margin. With syllables the learner almost stops cutting
(recall 0.02 to 0.04) and stores whole utterances as words ("lookattheblock"). Two causes are
visible, though neither was tested on its own:

* **The front end:** only 55 to 58% of true word boundaries fall on a syllable edge. Spelling is a
  poor stand-in for sonority (silent e; "th" split across syllables; "look at" becomes "loo kat").
* **The scorer:** utterances shrink to 3 to 5 units, so most gaps sit at an utterance edge, where
  the entropy-rise score has no neighbour to compare with. A larger unit alphabet also makes each
  context rarer. Loosening the rules helps here (backward cue off: 0.35).

So the syllable idea itself is not refuted; this front end and this scorer together fail. Any
retry needs a new declared test.

On this fresh speech, letters again did best with the backward cue off (0.673 against 0.590). That
makes three LLM corpora out of three, but it was not declared, and it hurt on the scripted corpus
(0.55).

## Declared before test 3: drop the backward cue (2026-12-17, Charith chose this route)

Written and committed before the run. The lead came from undeclared ablations on seeds 1 to 15,
so the test uses speech none of those runs saw.

* **Change:** `flags.cue_backward` becomes `false`, with `units: letters` and every other
  setting at its default. With one cue left, `require_agreement` has no effect.
* **Held-out speech:** new qwen3:14b nursery sessions, seeds 16 to 20, 100 turns each, at main
  79dbeb8. They have not been run before.
* **Decision rule:** adopt the change if boundary F1 on that speech is at least 0.03 higher than
  with the current defaults. Otherwise keep the backward cue.
* **Scripted corpus:** reported, but not a veto. Charith chose LLM speech as the bar, because the
  scripted parent's templated speech is artificial. Its last result was 0.667 with the backward
  cue and 0.55 without.
* **Also reported:** token F1, precision and recall, the curve, the ablations, and function-word
  P@10.

## Verdict on test 3: adopted, and `cue_backward` is now off by default

The test used fresh qwen3:14b seeds 16 to 20 (500 utterances), run at e2c0b43 with a clean tree.

| | Boundary P | Boundary R | Boundary F1 | Token F1 | FW P@10 |
|---|---|---|---|---|---|
| Old default | 0.54 | 0.62 | 0.580 | 0.332 | 0.3 |
| Backward cue off | 0.55 | 0.88 | **0.677** | **0.412** | 0.4 |

* The change won by +0.097, against the +0.03 needed, and was ahead in all 5 blocks (final block
  0.701 against 0.592).
* It also won on every earlier LLM corpus: 0.538 to 0.653, 0.447 to 0.605, and 0.590 to 0.673.
* **Cost:** it over-splits. Recall rose but precision did not, and the learned word list got less
  precise (0.36 to 0.29): "you ha ve the blo ck", "you dro pped".
* "the" and "you" now rank first and second as function words.
* **Scripted corpus** (reported, not a veto): F1 0.667 to 0.55.

Undeclared leads for later tests: `utterance_edges` on now adds a little (0.685 held-out, 0.574
scripted). `known_words` and `fw_context_diversity` still do almost nothing on LLM speech. The
forward cue now carries everything (off: 0.03).

## Declared before test 4: pauses in the counts (2026-12-17; Charith asked me to carry on unattended)

Written and committed before the run.

* **Change:** `flags.utterance_edges` becomes `true`, on top of the current defaults
  (`cue_backward: false`, `units: letters`). Pauses then enter the counts as an edge symbol.
* **Held-out speech:** new qwen3:14b nursery sessions, seeds 21 to 25, 100 turns each, at main
  4a56f9c. They have not been run before.
* **Decision rule:** adopt the change if boundary F1 on that speech is at least 0.03 higher than
  with the current defaults. Otherwise keep it off. (The undeclared lead from seeds 16 to 20 was
  only +0.008, so a pass is not expected.)
* **Scripted corpus:** reported, not a veto.

### Test 4 result: adopted

Seeds 21 to 25 (fresh, 100 turns each, qwen3:14b on main 4a56f9c, run on Charith's PC):

| | Boundary P | Boundary R | Boundary F1 | Token F1 | FW P@10 |
|---|---|---|---|---|---|
| Current defaults | .464 | .731 | .568 | .280 | 0.1 |
| `utterance_edges` on | .498 | .822 | **.620** | .324 | 0.2 |

* F1 rose by 0.052, above the declared 0.03 bar, so **`utterance_edges` is now on by default**.
* Prequential curve (five blocks): defaults .464/.575/.619/.609/.566, edges on
  .528/.676/.652/.702/.549. Edges on was ahead in four of five blocks; the last block was
  slightly lower (.549 vs .566). Noted, not part of the rule.
* Turning the backward cue back on hurt again (.475 and .494). `known_words` and
  `fw_context_diversity` are still no-ops on LLM speech.
* Why `known_words` does nothing here: qwen3 almost never says a word on its own, so only 14
  items qualified (mostly phrases), and known edges can only add cuts.
* Fresh held-out seeds are used up to 25; the next declared test needs seeds 26 and up.

## Running it

```bash
python scripts/stageA_run.py --live 8 --steps 300 --ablations
python scripts/stageA_run.py --corpus "runs/nursery/qwen3-14b_*/steps.jsonl" --ablations
```

Results are written to `runs/stageA/latest/stageA_results.json`.
