# Run archive

Every nursery, Stage A and Stage B run made on Charith's PC (Ollama caregiver), failed and successful,
copied from `runs/` of a local clone. `.jsonl` step logs are gzipped (`.jsonl.gz`); other files are as written.
Seeds are in each folder's name (`seedN`). Commit = git commit recorded in the folder's summary/results json
(nursery summary.json does not record one; see the commit noted per batch below).

Nursery batches and the main commit they ran on: seed 1 runs (qwen2.5 first run, scripted, replay): 52a97d4;
qwen2.5 pr3 + qwen3 seed 1: PR 3 branch 8a65fde; qwen3 seed1 limiter: 242a1a7; seeds 2-5 (+scripted, replays): 3ee57ab;
seeds 6-10: 3ee57ab; seeds 11-20: 79dbeb8; seeds 21-25: 4a56f9c.

| folder | what | commit |
|---|---|---|
| `nursery/_stageA_corpus` | Stage A training corpus: copies of the qwen3 caregiver logs, seeds 1 (limiter) and 2-5 | - |
| `nursery/_stageA_heldout` | Stage A held-out corpus 1 (test 1): copies of fresh qwen3 logs, seeds 6-10 | - |
| `nursery/_stageA_heldout2` | Stage A held-out corpus 2 (test 2): copies of fresh qwen3 logs, seeds 11-15 | - |
| `nursery/_stageA_heldout3` | Stage A held-out corpus 3 (test 3): copies of fresh qwen3 logs, seeds 16-20 | - |
| `nursery/_stageA_heldout4` | Stage A held-out corpus 4 (test 4): copies of fresh qwen3 logs, seeds 21-25 | - |
| `nursery/qwen2.5-7b_seed1_100` | nursery live qwen2.5:7b caregiver (first live run, before fixes) | 52a97d4 |
| `nursery/qwen2.5-7b_seed1_100_pr3` | nursery live qwen2.5:7b caregiver (after PR 3 fixes) | 8a65fde |
| `nursery/qwen3-14b_seed10_100` | nursery live qwen3:14b caregiver | 3ee57ab |
| `nursery/qwen3-14b_seed11_100` | nursery live qwen3:14b caregiver | 79dbeb8 |
| `nursery/qwen3-14b_seed12_100` | nursery live qwen3:14b caregiver | 79dbeb8 |
| `nursery/qwen3-14b_seed13_100` | nursery live qwen3:14b caregiver | 79dbeb8 |
| `nursery/qwen3-14b_seed14_100` | nursery live qwen3:14b caregiver | 79dbeb8 |
| `nursery/qwen3-14b_seed15_100` | nursery live qwen3:14b caregiver | 79dbeb8 |
| `nursery/qwen3-14b_seed16_100` | nursery live qwen3:14b caregiver | 79dbeb8 |
| `nursery/qwen3-14b_seed17_100` | nursery live qwen3:14b caregiver | 79dbeb8 |
| `nursery/qwen3-14b_seed18_100` | nursery live qwen3:14b caregiver | 79dbeb8 |
| `nursery/qwen3-14b_seed19_100` | nursery live qwen3:14b caregiver | 79dbeb8 |
| `nursery/qwen3-14b_seed1_100` | nursery live qwen3:14b caregiver | 8a65fde |
| `nursery/qwen3-14b_seed1_100_limiter` | nursery live qwen3:14b caregiver (action limiter run) | 242a1a7 |
| `nursery/qwen3-14b_seed20_100` | nursery live qwen3:14b caregiver | 79dbeb8 |
| `nursery/qwen3-14b_seed21_100` | nursery live qwen3:14b caregiver | 4a56f9c |
| `nursery/qwen3-14b_seed21_100_interrupted` | nursery live qwen3:14b, seed 21, INTERRUPTED after 43 turns (unused; rerun as qwen3-14b_seed21_100) | 79dbeb8 |
| `nursery/qwen3-14b_seed22_100` | nursery live qwen3:14b caregiver | 4a56f9c |
| `nursery/qwen3-14b_seed23_100` | nursery live qwen3:14b caregiver | 4a56f9c |
| `nursery/qwen3-14b_seed24_100` | nursery live qwen3:14b caregiver | 4a56f9c |
| `nursery/qwen3-14b_seed25_100` | nursery live qwen3:14b caregiver | 4a56f9c |
| `nursery/qwen3-14b_seed2_100` | nursery live qwen3:14b caregiver | 3ee57ab |
| `nursery/qwen3-14b_seed3_100` | nursery live qwen3:14b caregiver | 3ee57ab |
| `nursery/qwen3-14b_seed4_100` | nursery live qwen3:14b caregiver | 3ee57ab |
| `nursery/qwen3-14b_seed5_100` | nursery live qwen3:14b caregiver | 3ee57ab |
| `nursery/qwen3-14b_seed6_100` | nursery live qwen3:14b caregiver | 3ee57ab |
| `nursery/qwen3-14b_seed7_100` | nursery live qwen3:14b caregiver | 3ee57ab |
| `nursery/qwen3-14b_seed8_100` | nursery live qwen3:14b caregiver | 3ee57ab |
| `nursery/qwen3-14b_seed9_100` | nursery live qwen3:14b caregiver | 3ee57ab |
| `nursery/replay-qwen3-14b_seed1_100_limiter_seed101_100` | nursery replay control (caregiver speech replayed to another seed) | 3ee57ab |
| `nursery/replay-qwen3-14b_seed2_100_seed102_100` | nursery replay control (caregiver speech replayed to another seed) | 3ee57ab |
| `nursery/replay-qwen3-14b_seed3_100_seed103_100` | nursery replay control (caregiver speech replayed to another seed) | 3ee57ab |
| `nursery/replay-qwen3-14b_seed4_100_seed104_100` | nursery replay control (caregiver speech replayed to another seed) | 3ee57ab |
| `nursery/replay-qwen3-14b_seed5_100_seed105_100` | nursery replay control (caregiver speech replayed to another seed) | 3ee57ab |
| `nursery/replay_seed2_100` | nursery replay control (caregiver speech replayed to another seed) | 8a65fde |
| `nursery/scripted_seed1_100` | nursery scripted caregiver baseline | 52a97d4 |
| `nursery/scripted_seed1_100_main` | nursery scripted caregiver baseline | 3ee57ab |
| `nursery/scripted_seed2_100` | nursery scripted caregiver baseline | 3ee57ab |
| `nursery/scripted_seed3_100` | nursery scripted caregiver baseline | 3ee57ab |
| `nursery/scripted_seed4_100` | nursery scripted caregiver baseline | 3ee57ab |
| `nursery/scripted_seed5_100` | nursery scripted caregiver baseline | 3ee57ab |
| `stageA/heldout2_letters` | Stage A test 2, letter units (seeds 11-15) | 685a533 |
| `stageA/heldout2_syllables` | Stage A test 2, syllable units (declared change; failed) | 685a533 |
| `stageA/heldout3_default` | Stage A test 3, default (seeds 16-20) | e2c0b43 |
| `stageA/heldout3_nobackward` | Stage A test 3, backward cue off (declared change) | e2c0b43 |
| `stageA/heldout4_default` | Stage A test 4, default (seeds 21-25) | cc3813f |
| `stageA/heldout4_edges` | Stage A test 4, utterance_edges on (declared change) | cc3813f |
| `stageA/heldout_agree_off` | Stage A test 1, require_agreement off (declared change) | cac5d30 |
| `stageA/heldout_agree_on` | Stage A test 1, require_agreement on (seeds 6-10) | cac5d30 |
| `stageA/qwen3_corpus` | Stage A first run on qwen3 corpus (seeds 1-5) | 8e8ad8f |
| `stageA/t5_A_default` | Stage A on Stage B test 5 run A speech, default | 33c7cb4 |
| `stageA/t5_A_whole` | Stage A on Stage B test 5 run A speech, known_words_whole | 33c7cb4 |
| `stageA/t5_B_default` | Stage A on Stage B test 5 run B speech, default | 33c7cb4 |
| `stageA/t5_B_whole` | Stage A on Stage B test 5 run B speech, known_words_whole | 33c7cb4 |
| `stageB/qwen3_live` | Stage B first live run, qwen3:14b, seeds 31-34 + replay control (131-134) | 337fd63 |
| `stageB/qwen3_mixed` | Stage B mixed-colours world, qwen3:14b, seeds 41-44 + replay (141-144) | 04f6dad |
| `stageB/t5_A` | Stage B test 5 run A (bare words off), mixed colours, seeds 51-54 | 33c7cb4 |
| `stageB/t5_B` | Stage B test 5 run B (bare words on + known_words_whole), seeds 51-54 | 33c7cb4 |
