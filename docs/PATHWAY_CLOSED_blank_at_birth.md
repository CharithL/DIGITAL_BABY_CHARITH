# Pathway closed: the "blank at birth" nursery path (2026-12-17)

**Decision (Charith, 17 December 2026):** the current pathway is abandoned because of the gap below.
Everything built on it stays in the repository as a record and for reuse. Nothing has been deleted.

## The gap

The Stage 0 design (`stage0-womb-model-for-charith.md`, `CHARITH_STAGE0_GUIDE.md`) says CHARITH is
born already shaped by its womb experience:

* at "birth" it has a body map, an early forward model, internally pre-tuned vision, and
  familiarity with the caregiver's voice and the language's rhythm;
* **"No retraining":** nothing is reset or replaced at birth. Birth changes the environment and the
  filters, not the weights;
* Stage A is the womb's hearing continuing, on womb-filtered **sound**, so it has to work on audio,
  not text, because voice and prosody cannot come from tokens.

What was built instead:

1. **Stage 0** (PR 1) built the body: touch, the body map, the forward model and attribution. Its
   **hearing pathway (`audition`, `prenatal_filter`, `heartbeat`) was never built**, and the head
   region ended with 0 selective units.
2. **The nursery** (PR 2, 3) gave the infant a new, separate body: a grid seat with hands that reach
   cells, no skin and no touch receptors, and **hand-set attention biases** in place of
   womb-conditioned ones. Nothing from Stage 0 is loaded into it.
3. **Stage A** (PR 4, 5) started a **fresh** learner on **letters** (caregiver text with the spaces
   removed), not on sound.
4. **Stage B** (PR 6, 7) learned first words on top of that letter learner.

So the nursery CHARITH was effectively born with a blank brain plus reflexes, against the project's
own rule. Nobody decided this: each milestone was built on its own path and the hand-over from the
womb was never designed.

## What is closed

The pathway "nursery infant with built-in biases + Stage A on letters + Stage B on top" as the way
forward for CHARITH. No more experiments, tuning or tests are run on it.

## What is kept, and how it may be reused

| Kept | Status |
|---|---|
| Stage 0 womb code and results (`src/charith/baby/stage0/`, `docs/results/`) | The starting point of the next path. |
| Nursery world, caregiver backends (Ollama, scripted, replay), logs | Reusable as the world after birth, once the infant in it is the womb-born one. |
| Stage A and Stage B code, configs, results (`docs/stageA.md`, `docs/stageB.md`) | Record. Their algorithms (branching-entropy segmentation, the three-part attention gate) may be reused on sound, but their letter-trained results do not carry over. |
| `checkpoints/minds/t5_B.pkl` (brain rebuilt from Stage B test 5 run B) | Record only: a blank-at-birth brain. Do not use it as the starting point of the next path. |
| Brain checkpoint format (`language/checkpoint.py`) | Reusable for any learner. |
| 3D face (`src/charith/baby/face/`) | Reusable viewer: it reads whatever state the infant produces. |

## Conditions for the next path

Any next path must show, with an ablation each, that:

1. the learner that runs after birth is the **same** learner, with the **same** weights, that ran in
   the womb (no reset);
2. the womb gives CHARITH **hearing of low-pass, womb-filtered sound**, and the post-birth hearing
   continues on sound;
3. the womb's **body map** is the body CHARITH reaches and touches with after birth, or the two
   bodies are stated plainly as separate embodiments of the same algorithm;
4. a womb-conditioned CHARITH beats a blank-at-birth one on the infant benchmarks (voice and rhythm
   familiarity, word boundaries, word learning).
