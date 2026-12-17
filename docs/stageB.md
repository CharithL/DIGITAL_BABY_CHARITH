# Stage B: first words through the attention gate (milestone 3, first version)

CHARITH's word learner (`src/charith/baby/language/words.py`) binds word forms to what it
perceives:

* **Word forms** are the chunks that the Stage A segmenter cuts from what it hears.
* **Perception** is the shape and colour codes from its core object system.

A binding is stored only on turns that pass the gate. Every condition is judged from what
CHARITH itself perceives:

1. **Dominance:** last turn, one thing held at least half of its attention.
2. **Joint attention:** the caregiver was visibly looking at that thing. Caregiver head direction
   is now part of the percept, under the nursery flag `infant_sees_caregiver_gaze`.
3. **Contingency:** the exchange followed CHARITH's lead. Either it acted on the thing, or it
   attended to the thing before the caregiver cued it.

Speech heard at turn t is paired with last turn's attention, because that is when it was said.
The learner never reads names, the caregiver's `attending_to` field or the log, and a test checks
this. `world.code_seed` keeps CHARITH's perceptual codes stable across sessions, so one CHARITH
can live through many sessions.

## First results (scripted caregiver, support 0.3, 4 sessions × 300 turns, code seed 7)

At support 0.3 the caregiver often labels its own focus rather than CHARITH's, which is the
setting where a gate should matter.

| Condition | Bindings | Purity of true object words | Object words known |
|---|---|---|---|
| Full gate | 224 | **0.99** | 3 (ball, duck, box) |
| Gate off (bind to whatever CHARITH last looked at) | 705 | **0.64** | 4 |
| `gate_joint` off | 350 | 0.64 | 3 |
| `gate_dominance` off | 348 | 0.98 | 3 |
| `gate_contingent` off | 252 | 0.99 | 3 |
| Replay of the live caregiver's turns, blind to this CHARITH | 122 | 0.96 | 3 |
| `word_learning` off | 0 | – | 0 |

**Purity** is, for each true object word as CHARITH would hear it, the share of its gated
experience that was the right shape, averaged over the words bound at least 3 times. At support
1.0 the full gate gives 0.99 and gate off 0.93.

Grounded words found, decoded by the evaluator: `ball` → sphere, `duck` → duck, `box` → box, and
`cu`/`p` → cylinder and `blo` → cube. Those last three are fragments of "cup" and "block", because
Stage A over-splits.

## What this shows, and what it doesn't

* **The gate matters (milestone 3's ablation).** Without it, purity falls from 0.99 to 0.64 at
  low support. **Joint attention** is the condition that does the work.
* **Dominance and contingency don't earn their place yet.** They change what gets bound, but
  barely change purity.
* **The replay control** gets half the bindings and slightly lower purity. A sharper live-versus-
  replay test is needed.
* **The comprehension test is too easy, and it's confounded.** Each toy in this nursery has its
  own colour, so colour and shape always go together. The looking-while-listening pick is
  near-perfect in every condition, and colour words are never segmented on their own ("redball").
  A nursery with mixed colours (red and blue balls, red cups) is needed to separate colour words
  from shape words, and later to test the shape bias.
* All of this uses the scripted caregiver, and live qwen3:14b runs are still to come.
* None of these numbers were declared in advance. They are a first look, not a test.

## Mixed-colour nursery (`configs/nursery/mixed_colours.yaml`)

Shape and colour vary independently here: red and blue balls, red and yellow cups, green and
blue blocks, a yellow duck and a brown box. The run used the scripted caregiver, support 0.3, and
4 × 300 turns. It was exploratory and not declared in advance.

* **Object words track shape, not colour.** "ball" is a sphere in 96% of its bindings but red in
  only 75%. "duck", "box" and "cup" are 100% shape. The fragments of "block" ("blo", "ck") are a
  cube 98% of the time but blue only 62%.
* **Colour words barely form.** Only "red" was bound 3 or more times (100% red). The others
  appear only as fragments ("ow" for yellow, "blu"), because Stage A rarely cuts a colour word off
  the noun after it.
* Comprehension: shape 5/5, colour 4/5 (chance 1/5).

These are first signs that object words attach to shape. That is not yet the shape bias, which
is about generalising a *new* word to a *new* object of the same shape. That test needs novel
objects, and comes next.

## First live run (qwen3:14b, 4 sessions × 150 turns, seeds 31 to 34, at 337fd63)

Run on Charith's PC in the default nursery, with a replay control (the same speech replayed,
not responding to CHARITH). Not declared in advance.

| | Bindings | Shape purity | Shape words known | Colour words known | Comprehension shape | Comprehension colour |
|---|---|---|---|---|---|---|
| Live caregiver | 167 | 1.00 | 3 (ball, duck, box) | 0 | 5/5 | 3/5 |
| Replay control | 73 | 1.00 | 3 | 0 | 5/5 | 3/5 |

* **The gate works on LLM speech.** 167 of 596 attempts passed; the rest were blocked as not
  dominant (293), no object attended (109), caregiver-led (15) and not joint (12).
* **Live beats replay only in amount, not in quality.** The responsive caregiver fed the gate
  2.3 times as many bindings, but meaning quality is the same, because shape saturates in this
  world. The infant benchmark (a live caregiver gives better meanings than replay) is not shown yet.
* **Segmentation limits the lexicon.** "cup" and "block" were never found as whole words, so
  their meaning went to fragments: "cu"/"p" → cylinder (14 each), "blo"/"ck" → cube (58, 63).
  Function-word fragments were also bound: "t's", "tha", "wha" → box, "lik" → cylinder.
* **Colour cannot be told from shape here.** Each object has one colour, so the colour list is
  the noun list again; no colour word was segmented or bound. Colour comprehension 3/5 comes
  through the nouns. The mixed-colour nursery is needed for a live colour test.

## Live colour test (qwen3:14b, mixed-colour nursery, seeds 41 to 44, at 04f6dad)

| | Bindings | Shape purity | Colour words known | Comprehension shape | Comprehension colour |
|---|---|---|---|---|---|
| Live caregiver | 140 | .957 | 0 | 4/5 | 4/5 |
| Replay control | 76 | .975 | 0 | 4/5 | 4/5 |

* The caregiver said a colour word in 85 of 600 utterances (blue 31, red 29, green 15,
  yellow 9, brown 1), and colour is no longer tied to shape here.
* **The gate binds colour correctly, but only to fragments.** Stage A cuts "red ball" as
  "re dba ll" and "blue block" as "b lueb ...", so colour meaning lands on pieces that straddle
  two words ("ueb", "bl", "blu" → blue; "dba", "ll" → red). No colour word entered the lexicon
  whole (n = 0 for all five). Colour comprehension 4/5 comes from these fragments; brown, said
  once, is the miss.
* Live again equals replay in quality, with 1.8 times the bindings.
* **The bottleneck is now Stage A segmentation**, not the gate. Likely helps: the onset and
  silent-e syllable fixes, and a caregiver who sometimes says a word on its own ("blue!"), which
  infant-directed speech does and which would give `known_words` something to use.

## Declared before test 5: bare words and whole known words (2026-12-17; Charith chose "Caregiver says some bare words")

Written and committed before the run.

* **Why:** in the live colour test, colour meaning only reached fragments that straddle two words.
  Real caregivers say about one utterance in ten as a single word, and a word heard alone is a
  boundary signal that needs no statistics.
* **Change (two flags, adopted together or not at all):**
  * nursery `flags.caregiver_bare_words: true`: on about 15% of turns (`bare_word_rate`, chosen in
    code) the LLM is asked to say just one word, the colour or name of the toy it is attending
    to. The word is the LLM's choice.
  * Stage A `flags.known_words_whole: true`: a word already heard alone at least twice is kept
    whole, with no cut inside it, both when heard alone and inside running speech.
  * Scripted preview (mixed colours, seeds 51 to 54, support 0.3): with both, yellow and green are
    learned whole (purity 1.0), red and blue are pure but rarer; with either flag alone, no colour
    word is learned. On the scripted Stage A corpus, `known_words_whole` raised boundary F1 from
    .574 to .639.
* **Live runs:** qwen3:14b, mixed-colour nursery, 4 sessions × 150 turns, seeds 51 to 54 (fresh),
  code seed 7, default support. Run A: current defaults. Run B: both flags on.
* **Decision rule:** adopt both flags as defaults if all three hold:
  1. Run B has at least 2 colour words known whole (n ≥ 3) with mean colour purity at least 0.8,
     and more than run A;
  2. run B knows at least as many shape words as run A;
  3. on run A's speech (no bare-word requests), Stage A boundary F1 with `known_words_whole` on is
     no more than 0.01 below the current defaults (non-regression on ordinary LLM speech).
  Otherwise keep both off.
* **Also reported, not part of the rule:** how often the LLM obeyed a bare-word request,
  comprehension scores, Stage A F1 on run B's speech.

### Test 5 result: adopted

Fresh seeds 51 to 54, qwen3:14b, mixed-colour nursery, at 33c7cb4 (run on Charith's PC).

| | Bindings | Shape words known | Shape purity | Colour words known | Colour purity | Comprehension shape / colour |
|---|---|---|---|---|---|---|
| Run A (defaults) | 145 | 3 | .985 | 1 (red) | .769 | 4/5, 5/5 |
| Run B (both flags) | 129 | **5** | 1.00 | **2** (red, blue) | 1.00 | 5/5, 4/5 |

Stage A boundary F1 (token F1) on each run's speech:

| Speech | Defaults | `known_words_whole` on |
|---|---|---|
| Run A (no bare words) | .640 (.334) | .638 (.324) |
| Run B (bare words) | .635 (.343) | **.724 (.545)** |

* All three parts of the rule hold: 2 colour words known at purity 1.0, more than run A's 1;
  5 shape words against 3; on run A's speech F1 fell only .002 (bar .01). **Both flags are now on
  by default.**
* The gain needs both parts: either alone leaves F1 at about .64; together +.08 boundary F1 and
  +.20 token F1. This is the first time `known_words` has had a real effect on LLM speech.
* qwen3 obeyed 90 of 93 bare-word requests with one word, but chose toy names far more often than
  colours (cup 16, ball 14, block 14, box 12, blue 10, duck 6, red 5, yellow 1, green 1). So
  "cup" and "block" are now whole words (n 30 and 24, purity 1.0), while green, yellow and brown
  are still fragments.
* Side effect: short phrases heard alone become words too ("redball", "blueball", "redcup").
  They bind correctly (redball → sphere and red) but are two-word chunks.
* Run A learned "red" whole without help (n 13, purity .769), so the colour step is smaller than
  the shape step.

## Checkpoints: CHARITH's brain is kept

Every `stageB_run.py` run now saves the CHARITH it raised as `<out>/live/mind.pkl` (and
`<out>/replay/mind.pkl` for the replay control), with a readable `mind.pkl.json` beside it: the
Stage A and Stage B state, flags, the perceptual codes its words are bound to, and one lineage row
per nursery session it lived through. Files are never overwritten. `--from-mind PATH` keeps raising
a saved CHARITH (same `--code-seed` and nursery config, or it refuses), and the lineage carries
on. The format is `language/checkpoint.py`, shared with the 3D face. Gate ablations still start
from a new CHARITH, since they compare conditions.

## Running it

```bash
python scripts/stageB_run.py --sessions 4 --steps 300 --support 0.3 --ablations --replay-control
python scripts/stageB_run.py --sessions 4 --steps 300 --support 0.3 --nursery-config configs/nursery/mixed_colours.yaml
python scripts/stageB_run.py --caregiver ollama --model qwen3:14b --sessions 4 --steps 100 --first-seed 31
```
