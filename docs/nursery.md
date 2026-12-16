# Milestone 1: the nursery

A small room, CHARITH in a seat, a caregiver beside it, and a log of everything each one attends
to, does and says. Nothing in the nursery learns yet. It is the closed interaction loop that
Stage A (statistics of caregiver speech) and Stage B (first grounded words through the attention
gate) will plug into.

Code: `src/charith/baby/nursery/`. Defaults: `configs/nursery/default.yaml`.

## The parts

| Part | File | What it does |
|---|---|---|
| World | `world.py` | A 7×5 grid with a ball, a cup, a duck, two blocks and a box. Toys can be grasped, dropped, pushed, shaken, shown, given, pointed at, put in and put on. Every change is an event with an effect atom (MOVE, GRASP, RELEASE, CONTAIN, SUPPORT, APPEAR, DISAPPEAR, SHAKE, POINT). Things inside the box or the cup are hidden. |
| CHARITH | `infant.py` | Built-in side only: core attention biases (motion, novelty with habituation, caregiver cues, speech draws gaze to the face), simple hand actions and babble. Perceives objects as tracking slots with shape, colour and size codes, permuted per seed. Never sees a name. |
| Caregiver | `caregiver.py` | Three backends behind one interface: `ollama` (local LLM, structured JSON reply), `scripted` (rule-based follow-in labelling, no model needed, deterministic) and `replay` (plays back an earlier session's caregiver turns, blind to CHARITH: the recorded-speech control). |
| Loop and log | `session.py` | One turn: CHARITH perceives, hears last turn's speech, attends, acts, babbles; the world applies it; the caregiver sees the scene, CHARITH's visible behaviour and gaze, and replies; the world applies the caregiver's action. |
| Measures | `report.py` | Joint attention, follow-in labelling, contingency, Stage-B gate candidates, gaze statistics, effect atoms, LLM errors and latency, and a readable transcript. |

## The parent, never the brain

* The caregiver's reply reaches CHARITH only as **sound** (its utterance, lower-cased, as a letter
  stream with no spaces, since speech has no gaps between words; `hear_word_boundaries` turns
  spaces back on) and as **changes in the world** (a shown toy moves and is cued).
* The caregiver's `attending_to` field, its raw JSON and the object names are logged but never
  passed to CHARITH. A test checks that nothing CHARITH receives contains a string other than the
  sound stream.
* Language learners attach through `Learner.observe(t, percept, heard, own)`. None is attached yet,
  and no pretrained embedding is anywhere in the code.

## Flags (each with an ablation test in `tests/baby/nursery/test_nursery_ablations.py`)

`caregiver`, `caregiver_sees_gaze`, `caregiver_actions`, `infant_actions`, `babble`,
`attention_motion`, `attention_novelty`, `attention_cue`, `attention_speech`,
`hear_word_boundaries`. `caregiver.support` (0 to 1) is the scaffolding dial to fade later.

Scripted caregiver, 300 turns, mean of seeds 1 to 3:

| Condition | Joint attention | Contingent turns | Utterances naming the gazed thing | Gate candidates |
|---|---|---|---|---|
| Full | 0.92 | 0.79 | 0.76 | 91 |
| Caregiver can't see gaze | 0.44 | 0.23 | 0.47 | 29 |
| Support 0.2 | 0.39 | 0.40 | 0.46 | 55 |
| Replay of a live session | low | 0 | – | 0 |
| No caregiver | 0 | 0 | – | 0 |

A **gate candidate** is a turn meeting Stage B's three conditions (the thing dominates CHARITH's
attention at p ≥ 0.5, the caregiver attends to it too, the caregiver's focus follows what CHARITH
just looked at or did) where the caregiver also names it. It is measured, not acted on.

## Running it

```bash
python scripts/nursery_run.py --steps 200 --seed 1                         # scripted, no model needed
python scripts/nursery_run.py --caregiver ollama --model qwen3:14b --steps 100   # local Ollama (free)
python scripts/nursery_run.py --replay runs/nursery/<live run>/steps.jsonl  # recorded-speech control
python scripts/nursery_run.py --set '{"flags": {"caregiver_sees_gaze": false}}'
python scripts/nursery_report.py runs/nursery/<run> --transcript 40
```

The Ollama backend posts to `http://localhost:11434/api/chat` with `stream: false`, a JSON schema
in `format`, `think: false` (set `caregiver.ollama.think: null` for models that reject the field)
and a per-turn seed. Each turn is one call; a reply that fails validation is logged with its error
and the caregiver stays silent that turn. Use a stronger installed model with `--model` for
acceptance runs.

Each run folder holds `header.json` (config, digest, seed, commit, the slot and code maps needed
to decode the log), `steps.jsonl` (one record per turn) and `summary.json`.

Sample (scripted, seed 1; J joint, L labels the gazed thing, R responds to an act, G gate candidate):

```
   5 [JLRG] CHARITH looks at block2 (1.00), reach block2 | caregiver attends block2, says "the block! you have the block", point block2
   6 [JLG ] CHARITH looks at block2 (1.00) | caregiver attends block2, says "block!"
   8 [JR  ] CHARITH looks at ball (0.07), drop ball | caregiver attends ball, says "uh oh, down goes the block"
```

## First live run (2026-12-16, Charith's PC)

qwen2.5:7b (qwen3:14b was not installed), 100 turns, seed 1, commit 52a97d4. The loop worked:
about 0.6 s a turn after a 55 s model load. Contingent 0.95 and 82 gate candidates live; replaying
the same speech to seed 2 gave contingent 0 and 0 gate candidates, as designed. Problems found
and fixed in the next change:

* An utterance of JSON debris with a Chinese meta-comment passed the parser and reached CHARITH
  as speech; four replies looped past `num_predict` and broke the JSON; `max_words` was not
  enforced. Now `check_utterance` drops any utterance with symbols, other scripts, ids like
  `block2` or more than `max_words` words (logged as an error), and `num_predict` is 80.
* The model locked into "X X." templates ("Block block." 43 times; 14-word vocabulary, almost no
  function words, against 43 for the scripted parent). The prompt now asks it to vary its words
  and use little sentences with small words.
* It asked for an action on 96 of 100 turns, mostly showing or giving a toy already in the baby's
  hands (21 of 25 action errors). The prompt now says to act about one turn in five and never to
  show or give a held toy.

## Second live run (2026-12-16, PR 3 head 8a65fde)

qwen3:14b (pulled for acceptance) and qwen2.5:7b again, 100 turns, seed 1. The speech guard
worked: in each run one reply said "look, block2!" and was dropped; nothing else bad reached
CHARITH. qwen3:14b talks far better (vocabulary 40 against 18, real function words: the, you, at,
it; "push it again", "you have the duck") but still loops ("green block" 31 times), at 2.9 s a
turn. Replay control again gave contingent 0 and 0 gate candidates.

Both models acted on 99 of 100 turns despite the prompt, pinning CHARITH's gaze (switch rate
0.06, dominance 0.91) and cutting its own actions from 30 to 9. Fix: the Ollama backend now keeps
an LLM action only with probability `caregiver.llm_action_rate` (0.2) and never repeats the same
action on the same object within `llm_action_cooldown` (3) turns; dropped actions are logged in
`meta.suppressed_action`. The scene now tells the model what to call `block1`/`block2`, and replay
runs are named after their source so they no longer overwrite each other.

Limiter rerun (qwen3:14b, seed 1, commit 242a1a7): applied actions 99 → 13 (85 suppressed: 59
by rate, 26 by cooldown; the model still asks on 98 turns), CHARITH's own actions 9 → 20, gaze
switch rate 0.06 → 0.52, dominance 0.91 → 0.42, gaze on the caregiver's face 1% → 14%. No ids in
any reply; vocabulary 38, 40 distinct utterances, top repeat "you have the duck" 10 times.
Joint attention 0.97, contingent 0.83, gate candidates 79 → 29 (scripted parent: 39): the long
pointing-held stretches were inflating the count.

## Confirmation runs: milestone 1 closed (2026-12-16, main 3ee57ab)

qwen3:14b with the limiter, seeds 1 to 5, 100 turns each. Mean ± sd; columns are qwen3:14b,
scripted parent, and replay of each qwen3 run to seed N+100:

| Measure | qwen3:14b | Scripted | Replay |
|---|---|---|---|
| Joint attention | 0.96 ± 0.02 | 0.92 ± 0.02 | 0.27 ± 0.04 |
| Contingent turns | 0.80 ± 0.06 | 0.82 ± 0.04 | 0 |
| Names the gazed thing | 0.76 ± 0.06 | 0.76 ± 0.07 | 0.25 ± 0.04 |
| Responds to CHARITH's act | 0.38 ± 0.14 | 0.70 ± 0.09 | 0.09 ± 0.06 |
| Gate candidates | 28.2 ± 8.2 | 26.8 ± 9.1 | 0 |
| Infant actions | 16.2 ± 8.7 | 25.0 ± 8.0 | 9.8 ± 5.0 |
| Caregiver vocabulary | 40.2 ± 4.3 | 41.4 ± 2.1 | (same speech) |
| Latency per turn | 3.1 ± 0.3 s | – | – |

Speech errors: 0 in all five runs (no junk, ids, overlong or non-ASCII replies). Action errors: 3,
all `put_in` with the container named as the object and no target. The live-versus-replay contrast
holds in every seed. The clearest gap is responsiveness: qwen3 follows gaze as well as the scripted
parent but comments on what CHARITH just did half as often. Speech still centres on "look, the X!",
"look at the X", "you have the X" (top phrase 8 to 19 times a run).

## Not done yet

* qwen3's lower responsiveness and its `put_in` slips are left for a later prompt change.
* "look, the X!" is still the main template. Stage A will show whether the input is varied enough.
* Nothing learns. Stage A attaches a sequence learner to the sound stream; Stage B adds the
  lexicon and uses the gate.
* One world only. Project lesson from Path 3: a second nursery layout is needed before any
  transfer claim.
