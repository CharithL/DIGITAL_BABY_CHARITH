# The 3D face and CHARITH's trained brain

Written 2026-12-17. What the face is connected to, what was restored, and which behaviours come
from learning and which are built in.

## What trained state exists

| Stage | Saved learned state before today | Restored now |
|---|---|---|
| Stage 0 (womb body) | `checkpoint.pkl` per exposure-ladder run (body map, forward model, attribution) on the PC and in the cloud runs. | No. Stage 0 is a separate body simulation: its body map is not wired to the nursery's infant, which uses built-in attention and actions. Connecting them is a design step of its own, not a load. |
| Stage A (hearing, word cuts) | None. Every run built a fresh `SequenceLearner` and dropped it at the end. | Yes, inside the Stage B brain below. |
| Stage B (words bound to things) | None. Same as Stage A. Only logs were kept. | Yes: `checkpoints/minds/t5_B.pkl`. |
| Nursery infant (attention, hands, babble) | Nothing to save: fixed built-in biases with no learning. | Not needed. |

## How the Stage B brain was restored

`scripts/mind_rebuild.py` replayed the four logged sessions of Stage B test 5 run B (live
qwen3:14b caregiver, mixed-colours nursery, seeds 51-54, code `33c7cb4`, Stage A
`known_words_whole` on) into one fresh brain, in order, with each session's own seed and config and
its own logged caregiver turns. Every turn of CHARITH's behaviour (gaze, action, babble, what it
heard) and every world snapshot matched the log, in all 600 turns. The result equals the original
run's reported brain exactly: 129 gated bindings, the same gate tally (passed 129, not dominant
306, no object attended 148, not joint 10, caregiver led 3), comprehension shape 5/5 and colour
4/5. Grounded words include `cup`, `duck`, `block`, `ball`, `box`, `blue`, `red`, `gre|en`, plus
fragments and phrases (`redball`, `blueball`, `wha`, `t's`).

The checkpoint, its readable metadata (`.json`) and its evaluation (`.eval.json`) are in
`checkpoints/minds/`. Format and rules: `src/charith/baby/language/checkpoint.py` (never
overwrite; lineage of sessions; refuse a different `code_seed` or different perceptual codes).
Stage B runs now save a checkpoint after every run (PR 7).

## Learned versus built in, behaviour by behaviour

| What you see | Source |
|---|---|
| Where the eyes and head point (toy or your face) | **Built in.** Softmax over core attention biases (motion, novelty, caregiver cues, speech onset, holding, inertia). Nothing learned changes it yet. |
| Saccade jitter vs steady fixation | **Built in.** Display of the attention dominance on that turn. |
| Reach, grasp, push, shake, drop | **Built in.** Random hand actions on the attended toy at a fixed rate; the world decides what happens. |
| Babble and lip movement | **Built in.** Random syllables from the configured list. CHARITH does not say words. |
| "CHARITH heard" (letters, no spaces) | **Built in** transduction of what you said. |
| "CHARITH's cuts" (how it splits what it heard) | **Learned** (Stage A): statistics of everything it has heard, carried over from the restored brain and growing as you talk. |
| Gate flash and eyebrow raise | **Learned event**: it fires only on turns where Stage B stores a word-thing pair (the attention gate passed). The gate's rules are built in; what gets stored is learned. |
| Grounded words table | **Learned** (Stage B): word meanings over shape and colour codes, carried over from the restored brain. Names next to codes are the evaluator's decoding; CHARITH never sees names. |
| Caregiver ring, joint-attention glow | Display of the caregiver's (your) attention and the joint-attention measure. |

So today the face shows learning in its panel and in the gate "aha", but its looking and doing are
still the infant's built-in biases. Learned words do not yet steer CHARITH's eyes: hearing "duck"
does not make it look at the duck, although the brain can pick the duck in the comprehension test.
Wiring comprehension into attention (looking-while-listening) is the natural next integration, and
it belongs in the learning code with its own flag and ablation, not in the face.

## Missing pieces found before merging

1. **Comprehension does not drive attention** (above). Needs a flagged attention term in
   `nursery/infant.py`, tested like every other bias.
2. **Stage 0 is not connected** to the nursery infant. Its learned body map could later supply
   the hand and reach model; that needs a design.
3. **One room only.** The restored brain was raised in the mixed-colours room; the default room has
   the same shapes and colours, so its codes match, but the face should be started in the room the
   brain grew up in (the docs say how).
4. **Run results were not archived.** Checkpoints are now in git (`checkpoints/minds/`); the
   Stage A/B thread is archiving run summaries.
5. **Pickle checkpoints** run code when loaded: load only checkpoints made in this project.
