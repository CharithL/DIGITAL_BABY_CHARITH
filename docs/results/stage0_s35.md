# Stage 0, S3.5 integration checkpoint

- **Part 1.** Baseline (held-out grid of 2026-11-18): S3 fails.
- **Part 2.** S1 revision: realistic womb contact, fitted on calibration seeds and frozen.
- **Part 3.** S3 revision and the held-out re-run (added when it is done).

## Part 1. Baseline (held-out grid of 2026-11-18): S3 fails

**Result.** No body map formed. In all 50 held-out runs (10 conditions × seeds 1–5 × 50,000
steps) the body map has **zero single-part units**, and none of the 54 calibration settings
(seeds 101–103) beats the shuffled-label null. The womb touches CHARITH on **3.3% of steps**, and
only **21% of co-active receptor pairs lie within one body region**. The units code posture, not
touch. The womb's touch statistics, rather than the learning rule, are the first suspect, so S6
and S7 are parked until S3.5 passes (see "Parked work").

Every world or model change made after results were seen is in
[`stage0_changelog.md`](stage0_changelog.md).

### What ran

| | |
|---|---|
| Grid | `runs/s35`: FULL, env_womb_rigid, env_open, env_bed, no_twitches, pairing_shuffle, no_weak_early_muscle, no_efference_copy, efference_shuffle, no_proprio; held-out seeds 1–5; 50,000 steps |
| Command (recovered from the run configs) | `python scripts/stage0_ablation.py --conditions <the 10 above> --seeds heldout --steps 50000 --out runs/s35 --config configs/stage0/calibrated.yaml --set '{"lateral_dynamics": false, "params": {"probes": {"every": 10000}}}'` |
| Body map | **The guide defaults with `lambda_usage` = 4**: `eta0` 0.05, `radius` [3.0, 0.7] (Gaussian neighbourhood, the S3 path), `touch_weight` 1.0, `drive_sigma2` 2.0 |
| Not used | The "best calibration point" (`eta0` 0.2, `radius` [1.0, 0.1], `touch_weight` 2.0) sat in `default.yaml` from 19:16 and was reverted before the grid launched at 19:21. All 54 settings had tied at a single-part fraction of 0, so no setting was best |
| Attribution thresholds | the likelihood refit in `configs/stage0/calibrated.yaml` (`tau_E` −43.6, `s_E` 21.0, `tau_R` 3.08, `s_R` 0.78), fitted on the `cal_s5` sessions |
| Config digests | FULL `f9430d0f7672`; one digest per condition, identical across its 5 seeds; apart from each condition's own flags, all 50 configs are identical |
| Runtime | 1.56 s per 1,000 steps on average (1.07–1.75), about 80 s per run, 8 runs in parallel |

### Body map: no selective units

Probe: each region touched 10 times with 3 neighbouring receptors at pressure 0.7, responses
`exp(-d2 / sigma2)` with `sigma2 = 0.5 x median d2`, single-part unit = SI > 0.5, null = 100
shuffles of the receptor-to-region labels.

| Condition | Single-part fraction, seeds 1–5 | Null 95th pct. (mean) | Mean SI | Beats null |
|---|---|---|---|---|
| FULL | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.000 | 0.009 | 0/5 |
| env_womb_rigid | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.000 | 0.020 | 0/5 |
| env_open | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.000 | 0.007 | 0/5 |
| env_bed | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.003 | 0.011 | 0/5 |
| no_twitches | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.000 | 0.010 | 0/5 |
| pairing_shuffle | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.000 | 0.010 | 0/5 |
| no_weak_early_muscle | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.000 | 0.011 | 0/5 |
| no_efference_copy | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.000 | 0.009 | 0/5 |
| efference_shuffle | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.000 | 0.009 | 0/5 |
| no_proprio | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.000 | 0.001 | 0/5 |

The guide's predictions (womb beats bed, Yamada et al. 2016; soft beats rigid, Kim et al. 2022)
cannot be tested on these maps: every condition is at zero.

### Calibration: nothing above the null

| Grid | Probe width | Settings × seeds | Runs above the null | Largest single-part fraction |
|---|---|---|---|---|
| `cal_bm` | the model's drive width (2.0) | 54 × 3 | 0 | 0.203 (below its null) |
| `cal_bm2` | 0.5 × median d2 (the held-out probe) | 54 × 3 | 0 | 0.031 |

The grid crossed `eta0` {0.05, 0.2} × `lambda_usage` {0, 4, 20} × `radius` {[3.0, 0.3],
[1.0, 0.1], [3.0, 0.7]} × `touch_weight` {1, 2, 3}. Two caveats:

- **Calibration and held-out used different learning rules.** Both calibration grids ran with
  `lateral_dynamics: true` (E/I settling replaces the Gaussian neighbourhood); the held-out grid
  ran with `lateral_dynamics: false`.
- **`radius` was inert in calibration.** All 162 groups that differ only in `radius` gave
  bit-identical results. With the current code, `radius` changes the weights (by up to 0.90
  after 3,000 steps) only when lateral dynamics are off, and not at all when they are on. So the
  calibration tested 18 distinct settings, none of them on the held-out learning rule. The
  body-map module was untracked at the time, so its code then cannot be recovered.

### Contact statistics

Means over seeds 1–5 (from `ContactStats`; an onset is a receptor going from 0 to above
threshold).

| Condition | Touch on % of steps | Onsets /1k (wall, self) | Distinct sets /1k | Receptors ever touched | Within-region co-activation |
|---|---|---|---|---|---|
| FULL (womb) | 3.3 | 10.5 (2.0, 8.5) | 6.7 | 16.6 / 48 | 0.211 |
| env_womb_rigid | 7.7 | 15.9 (7.2, 8.7) | 10.5 | 17.4 / 48 | 0.130 |
| env_open | 2.5 | 7.5 (0.0, 7.5) | 4.4 | 14.4 / 48 | 0.260 |
| env_bed | 2.9 | 4.8 (0.0, 4.8) | 2.7 | 11.4 / 48 | 0.229 |
| no_twitches | 3.2 | 9.6 (2.0, 7.6) | 6.3 | 16.4 / 48 | 0.215 |
| pairing_shuffle | 3.3 | 10.5 (2.0, 8.5) | 6.7 | 16.6 / 48 | 0.211 |
| no_weak_early_muscle | 5.7 | 18.9 (4.7, 14.2) | 11.8 | 22.6 / 48 | 0.203 |

*Within-region co-activation* is the share of co-active receptor pairs (summed over steps) whose
two receptors lie in the same region. In the womb, onsets per 1,000 steps by region are head
4.06, arms 2.01 and 2.10, legs 1.13 and 1.18, torso 0.02.

What this means for the map:

- **Touch is rare.** On 96.7% of womb steps no receptor is touched, and two thirds of the
  receptors are never touched in a whole run. Only 8–10 of the 48 touch channels have a running
  variance above 1e-5 at the end of a run.
- **Touch rarely stays inside one part.** Most touch is self-touch (8.5 of 10.5 onsets per
  1,000 steps), and a double touch puts a hand and the face on at once, so 79% of co-active
  pairs span two regions.
- **The trunk is not touched.** The head and torso are fixed in the arena and the rest posture
  clears the wall, so the wall only ever meets the limbs (torso onsets 0.02 per 1,000 steps).

### What the units code

From `final_maps.npz` of the five FULL runs: a median of 10–14% of each unit's weight energy is
in the 48 touch channels and 86–90% in the 16 position channels. Decoding the position part of
each unit's weights back to joint angles puts every unit near the curled rest posture: the
median gap between a hand and the face rim is 1.03–1.05 (rest posture: 0.89), and no unit's
posture puts a hand within 0.6 of the face. So the units are posture prototypes around the rest
posture, in which the arm is already near the face (the "arm-near-face" units seen earlier),
rather than touch-selective units.

### Womb vs bed at both bed-gravity values

Bed gravity was raised from 2.5 to 4.0 after womb and bed contact came out close (change log,
entry 2). The model's mass, length and torque units are not calibrated to physical units, so 4.0
cannot be derived from the body's physics. Both values are reported instead (supine bed:
`support_friction` = 0.5 × normal gravity; held-out seeds 1–5, same code and config as above;
`runs/s35_bed_g2.5`).

| Environment | Touch on % of steps | Onsets /1k | Distinct sets /1k | Receptors ever touched | Within-region co-activation | Single-part fraction |
|---|---|---|---|---|---|---|
| womb | 3.3 | 10.5 | 6.7 | 16.6 | 0.211 | 0.000 |
| bed, gravity 4.0 (friction 2.0) | 2.9 | 4.8 | 2.7 | 11.4 | 0.229 | 0.000 |
| bed, gravity 2.5 (friction 1.25) | 3.0 | 7.4 | 4.2 | 16.0 | 0.249 | 0.000 |

The womb has more touch than the bed in 5 of 5 seeds at either value, on both duty and onsets.
The size of the gap depends on the value: the bed has 30% fewer onsets than the womb at
gravity 2.5 and 54% fewer at 4.0. Selectivity is zero everywhere, so the body-map comparison is
uninformative at either value.

### Forward model and attribution (the baseline for S4 and S5)

Forward model, horizon 1 (mean squared error of the normalised sensory vector):

| Condition | All steps: action / twin | Self-contact onsets: action / twin | Onsets, touch channels only: action / twin | Action beats twin at onsets (all / touch) |
|---|---|---|---|---|
| FULL | 0.0564 / 0.0613 | 1.7703 / 1.8019 | 2.2039 / 2.2043 | 5/5, 5/5 |
| no_efference_copy | 0.0613 / 0.0613 | 1.8019 / 1.8019 | 2.2043 / 2.2043 | 0/5, 0/5 |
| efference_shuffle | 0.0611 / 0.0613 | 1.8004 / 1.8019 | 2.2044 / 2.2043 | 5/5, 3/5 |
| no_proprio | 0.2986 / 0.2987 | 1.8706 / 1.8740 | 2.1193 / 2.1240 | 5/5, 5/5 |
| env_bed | 0.0389 / 0.0405 | 1.5893 / 1.6037 | 2.0381 / 2.0390 | 5/5, 5/5 |

S4 passes its letter (the action model's error is below the twin's at self-contact onsets in
5/5 seeds), but the gain is proprioceptive: on the touch channels alone it is 0.0004 of 2.204
(0.02%).

Attribution (sealed 4,000-step intervention session at the end of each run):

| Condition | AUC, seeds 1–5 | Mean | Movement events | Touch events | ECE of p_self | Orient: self / external cheek |
|---|---|---|---|---|---|---|
| FULL | 0.680, 0.699, 0.664, 0.660, 0.725 | 0.686 | 0.802 | 0.646 | 0.315 | 0.118 / 0.340 |
| no_efference_copy | 0.500, 0.500, 0.500, 0.500, 0.500 | 0.500 | 0.500 | 0.500 | 0.320 | 0.126 / 0.350 |
| efference_shuffle | 0.546, 0.552, 0.575, 0.500, 0.575 | 0.550 | 0.493 | 0.622 | 0.315 | 0.125 / 0.348 |
| no_proprio | 0.730, 0.748, 0.780, 0.726, 0.789 | 0.754 | 0.564 | 0.820 | 0.136 | 0.086 / 0.280 |
| pairing_shuffle | 0.701, 0.685, 0.816, 0.704, 0.772 | 0.735 | 0.518 | 0.784 | 0.175 | 0.098 / 0.290 |

- **Base rate.** The sessions are 72.6% self events (own movement 87, self-contact 88, external
  touch 26, mixed 22, passive movement 18), so the ECE of 0.315 is against a 72.6% base rate.
- **`tau_E` = −43.6** makes the refitted rule call an event "self" even when the twin predicts
  better: passive movement gets a mean `p_self` of 0.77. The refit learned the session's self
  share.
- **Removing proprioception raises the AUC** (0.754 vs 0.686), with the movement AUC falling to
  0.564 and the touch AUC rising to 0.820.
- **The orienting gap survives `efference_copy=False`** (0.126 vs 0.350), so under the guide's
  rule it is an encoded difference, not learned discrimination.

### Provenance and reproduction

- **Reproduced exactly.** Rerunning FULL and env_bed for seed 1 from this commit with the command
  above gives byte-identical `metrics.json`, `events.jsonl`, step logs, `final_maps.npz` and
  `session.npz`, provided the numerical stack matches the original: Python 3.11.9, numpy 1.26.4,
  scipy 1.16.3, single-threaded BLAS. With numpy 2.4.6 the step logs (float32) and events are
  still identical, but end-of-run session values differ by up to 4e-12. This commit sets the S7
  flags off by default (`waves`, `visual_plasticity`), which changes the FULL digest to
  `710f05d877d5` and no output: a FULL seed-1 run with the new defaults is byte-identical
  again. Adding `"waves": true, "visual_plasticity": true` to `--set` restores the original
  digest `f9430d0f7672`.
- **The grid ran from an uncommitted tree.** S3–S7 were untracked, and three S7 modules were
  edited while the grid ran (19:22–19:23). The byte-identical reproduction shows those edits did
  not reach it.
- **Workers read `default.yaml` per task**, so one grid can mix configs. The 50 configs of this
  grid are consistent.
- **The first S3.5 grid is gone.** In it, 15 runs carry unused predictor parameters: they read a
  `default.yaml` to which the predictor block had been added mid-grid (the snapshots date that
  addition to 18:42–18:44). That grid's folders and records were overwritten, so the count can
  no longer be re-checked from disk.
- **The S1 contact grid (`runs/s1`) ran on held-out seeds 1–3** (change log, "Seed hygiene").

### Parked work

- **S6** (E/I lateral dynamics and maturation dials) is built and tested, but `lateral_dynamics`
  now defaults to `false`. S6's lateral dynamics change the body-map update, so its curves mean
  nothing on a map with no selectivity. **S6.5 has not been run.**
- **S7** (internal waves `agent/spontaneous.py`, visual map `learner/visual_map.py`, scenes
  `world/scenes.py` and the visual probes) is committed as work in progress. Its flags `waves`
  and `visual_plasticity` default to `false`, and the visual pathway is not wired into
  `Stage0Agent`. The guide gates S7 on S6.5 and S6.5 on S3.5.

## Part 2. S1 revision: realistic womb contact (fitted on calibration seeds, frozen)

**Why.** A fetus is touched almost constantly by the wall, fluid, cord and placenta (Marx & Nagy
2017). In the S1 world it floated in a roomy ellipse with a fixed trunk.

**Diagnosis first** (`scripts/stage0_contact_diagnostics.py`, collision model, seeds 101–103).
Tightening the ellipse barely changed touch, for two reasons:

- **The threshold removes resting contact.** At 0.9 × the S1 axes the limbs rest on the wall on
  93% of steps, but 97% of that contact reads below the 0.05 receptor threshold. The wall is
  about 20× stiffer than the passive tone holding a limb against it, so a resting limb indents
  it by a few thousandths.
- **The fixed trunk never touches, or saturates.** The head and torso never meet the wall at
  scale ≥ 0.9, and at 0.8 the head is pinned at pressure 1 on every step.

**The continuous contact model** (`contact_model: continuous`, the new default; `collision`
keeps the S1 world unchanged and reproduces all 171 baseline metrics of the held-out FULL seed-1
run exactly):

- **A softer wall** that a resting limb indents measurably.
- **A wall that tightens with age.** It is the S1 room at 24 weeks and 0.92 × the axes at
  40 weeks.
- **A slowly moving wall.** The frame drifts and rotates around the fixed trunk (smoothed
  Ornstein–Uhlenbeck process, τ = 10 s).
- **Out-of-plane contact on the back and buttocks.** In the womb it comes from a drifting wall;
  in bed the mattress gives a constant indentation; open has none.
- **Skin spread within a segment**, never across a joint. Wall indentation is sampled at 9 points
  per limb segment, because the elbow and knee have no receptor.

Change log entries 17–26 hold the declarations, the corrections made after smoke tests and after
the fit grid, and the selection rule.

**Fit** (womb, seeds 101–103 only, 9 settings): the declared rule selected
`contact.cramp` = [1.0, 0.92] and `contact.wall_k` = 1.5. That is the loosest wall meeting
every target; 0.92 with stiffness 3.0 missed the duty target without the torso.

**Contact statistics of the frozen world** (`runs/contact_envs`, commit `a0267c2`, seeds
101–103, 50,000 steps, learners off, means over seeds):

| Environment | Contact model | Touch on % of steps (without torso) | Head / torso / arms / legs, % of steps | Pressure-change correlation within / across regions (ratio) | Episode mean / median (steps) | Wall pressure in contact, median (saturated) | Twitches changing touch on the moving limb, % / median share of the change on it |
|---|---|---|---|---|---|---|---|
| womb | continuous | 99.5 (53.2) | 1.3 / 99.5 / 23.4 / 36.4 | 0.205 / 0.012 (17.1×) | 138 / 14 | 0.35 (0.4%) | 33 / 0.89 |
| womb | collision | 3.3 (3.3) | 1.9 / 0.0 / 1.5 / 0.5 | 0.067 / 0.040 (1.7×) | 7 / 5 | 0.07 (0.0%) | 0 / 0.77 |
| womb_rigid | continuous | 99.9 (60.3) | 0.5 / 99.9 / 32.0 / 44.4 | 0.164 / 0.004 (37.6×) | 175 / 12 | 0.99 (100%, binary by design) | 17 / 1.00 |
| womb_rigid | collision | 7.5 (7.5) | 1.9 / 0.0 / 2.3 / 3.0 | 0.042 / 0.006 (6.9×) | 9 / 6 | 0.99 (100%, binary by design) | 2 / 1.00 |
| bed, gravity 4.0 | continuous | 100.0 (2.7) | 1.9 / 100.0 / 1.4 / 0.1 | 0.258 / 0.072 (3.6×) | 735 / 7 | 0.51 (0.0%), the mattress | 1 / 0.71 |
| bed, gravity 4.0 | collision | 2.8 (2.7) | 1.9 / 0.0 / 1.4 / 0.1 | 0.074 / 0.069 (1.1×) | 13 / 8 | — | 1 / 0.53 |
| bed, gravity 2.5 | continuous | 100.0 (2.9) | 2.0 / 100.0 / 1.5 / 0.1 | 0.214 / 0.058 (3.7×) | 459 / 6 | 0.51 (0.0%), the mattress | 2 / 0.71 |
| bed, gravity 2.5 | collision | 2.9 (2.9) | 2.0 / 0.0 / 1.5 / 0.1 | 0.053 / 0.037 (1.4×) | 9 / 6 | — | 2 / 0.53 |
| open | continuous | 2.4 (2.4) | 1.8 / 0.0 / 1.2 / 0.1 | 0.249 / 0.067 (3.7×) | 7 / 5 | — | 0 / 0.74 |
| open | collision | 2.4 (2.4) | 1.8 / 0.0 / 1.2 / 0.1 | 0.055 / 0.053 (1.0×) | 7 / 5 | — | 0 / 0.56 |

**Targets** (declared before the fit; change log 17): the continuous womb has touch on ≥ 50% of
steps, with or without the torso receptors, on every calibration seed. Its within-region
correlation of pressure changes is 17× the across-region one (target ≥ 2×).

**Contrast with the other environments.** Intrauterine touch is now far more correlated within
body parts than touch in bed or open (17× against 3.6–3.7×), as Yamada et al. 2016 found for
their fetal model. Outside the womb, touch without the torso stays as rare as in the S1 world
(2.4–2.9% of steps).
