# Stage 0, S3.5 integration checkpoint

- **Part 1.** Baseline (held-out grid of 2026-11-18): S3 fails.
- **Part 2.** S1 revision: realistic womb contact, fitted on calibration seeds and frozen.
- **Part 3.** S3 revision and the held-out re-run: S3 still fails under the declared rules (a
  negative result); S4 and S5 meet their bars; the orienting check fails.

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

- **Reproduced exactly.** Rerunning FULL and env_bed for seed 1 from the baseline commit
  `f46ed6d` with the command above gives byte-identical `metrics.json`, `events.jsonl`, step
  logs, `final_maps.npz` and `session.npz`, provided the numerical stack matches the original:
  Python 3.11.9, numpy 1.26.4, scipy 1.16.3, single-threaded BLAS. With numpy 2.4.6 the step logs
  (float32) and events are still identical, but end-of-run session values differ by up to 4e-12.
- **Digests.** `f46ed6d` sets the S7 flags off by default (`waves`, `visual_plasticity`). That
  changes the FULL digest to `710f05d877d5` and no output: a FULL seed-1 run with those defaults
  is byte-identical again. Adding `"waves": true, "visual_plasticity": true` to `--set` restores
  the original digest `f9430d0f7672`.
- **Later commits change the defaults.** They move to the continuous contact model, split maps,
  gating and the protomap, so the baseline is reproduced by checking out `f46ed6d`, not by flags
  on later commits. `contact_model: collision` alone reproduces the S1 world exactly: all 171
  baseline metrics of FULL seed 1 with the S3 learner as it then was (Part 2).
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

## Part 3. S3 revision and the held-out re-run

### What changed since the baseline

Every change was declared in the change log before the runs that judge it.

- **World (Part 2; entries 17–25).** The continuous contact model, fitted on calibration seeds and
  frozen.
- **Body map (entry 26).** A touch map on the 48 touch channels and a position map on the 16
  proprioceptive channels (`body_map_input: split`; `joint` keeps the S3 map). Touch learning
  is gated by centred touch activity, i.e. some receptor more than 0.05 from its running mean.
  The probe presses each region with the run's own median patch size and pressure, on top of
  the receptors' running-mean pressure. The joint map holds posture at its running mean and is
  also scored on its touch weights alone.
- **Protomap (entry 26).** `touch_protomap` (part of FULL) runs a 5,000-step early active-sleep
  phase of spontaneous skin waves before movement starts. The waves come from receptor positions
  in an extended reference posture only, never segment or region ids (proved by
  `test_wave_generator_gets_no_segment_or_region_ids`). The state at the end of that phase is the
  waves-only map.
- **Body-map calibration (entries 27–28).** No setting beat the waves-only map on calibration
  seeds, so the guide defaults were kept: `eta0` 0.05, λ 4, `radius` [3.0, 0.7].
- **S4 (entry 29).** Gains per modality and horizon. The bar is the touch-only gain at
  self-generated contact onsets, i.e. onsets with a motor command in the last 3 steps, since the
  drifting wall now makes onsets of its own.
- **S5 (entries 29–31).**
  - The likelihood refit is dropped. Thresholds are refit on calibration sessions with equal
    self and external events, and tau_E is never below 0: tau_E 8.39, s_E 11.19, tau_R 5.52,
    s_R 1.00.
  - External, mixed and cheek touches use the run's own self-touch pressure, patch size and
    duration.
  - A self contact needs a recent motor command; wall-drift contacts are reported apart.
  - ECE is stated at a 50% base rate, and AUC is reported per intervention type.
- **Provenance (review section 5).** Configs are resolved once at launch into `grid.json`, and
  workers read only that. Every run carries the commit and a dirty flag; dirty launches are
  refused.

### What ran

`runs/s35r`: `python scripts/stage0_ablation.py --group s35r --seeds heldout --steps 50000 --out runs/s35r --config configs/stage0/attribution_balanced.yaml`.
That is 14 conditions × held-out seeds 1–5 = 70 runs, from commit `776487d` (clean), with
numpy 1.26.4. Tables come from `python scripts/stage0_s35r_report.py --out runs/s35r`.

### Verdict

| Bar (held-out seeds 1–5; ≥ 4 of 5 seeds and on the mean) | Result | |
|---|---|---|
| **S3**: the touch map beats the shuffled-label null | 4/5, mean 0.034 vs 0.000 | met |
| **S3**: with `touch_protomap` on, it also beats the waves-only map | 0/5, mean 0.034 vs 0.103 | **not met: S3 fails** |
| **S4**: touch-only gain at self-generated contact onsets, horizon 1 | 5/5, +0.5% (proprio +7.0%); 0/5 with `efference_copy=False` and with `efference_shuffle` | met, small |
| **S5**: motor-evidence AUC, self vs external (balanced) | 5/5 above chance, mean 0.693; `efference_copy=False` 0.500, `efference_shuffle` 0.532 | met |
| **Orienting** (guide: the difference must disappear without the efference copy) | gap −0.048, and −0.054 without the efference copy | **failed** |

**S3 fails under the declared protocol, and is reported as a negative result.** Nothing was
tuned after the held-out runs.

**What did change.** For the first time a body map shows above-null selectivity: the
continuous womb's touch map beats its null in 4 of 5 seeds, against 0 of 50 baseline runs. By
margin over each run's own null, the continuous womb beats bed (both gravities), open and the S1
collision world in 5 of 5 seeds.

**What failed.** Womb experience after the wave phase did not raise selectivity above the
waves-only map. In the declared analysis this comparison is weak, though:

- **The probe confounds region with stimulus strength.** It presses each region with that
  region's own median pressure and patch, so stimulus strength differs by region.
- **That inflates nulls.** Strength alone can then make units look selective; the waves-only
  map's margin over its own null averages −0.010.

A post-hoc sensitivity analysis with one run-wide pressure and patch reverses that comparison
(5/5), but also shows that the waves add nothing. It is not a pass rule (change log 32). The
decision on the probe is left open below.

### S3: the body map

Declared probe: each region pressed with its own median patch size and pressure from the run, on
top of the running-mean background; 100 label shuffles. "Waves-only map" is the state at the end
of the wave phase, probed at the end of the run with the same stimuli.

| Condition | Single-part fraction, seeds | Null 95th pct. (mean) | Beats null | Waves-only map | Beats waves-only | Units winning on touch steps (≥ 1%) | S3 pass |
|---|---|---|---|---|---|---|---|
| FULL | 0.016, 0.047, 0.047, 0.000, 0.062 | 0.000 | 4/5 (mean 0.034 vs 0.000) | 0.047, 0.094, 0.078, 0.078, 0.219 | 0/5 (mean 0.034 vs 0.103) | 64.0 (64.0) | fail |
| no_touch_protomap | 0.016, 0.000, 0.000, 0.016, 0.031 | 0.003 | 3/5 (mean 0.013 vs 0.003) | — | — | 64.0 (64.0) | fail |
| body_map_joint | 0.000, 0.000, 0.047, 0.000, 0.000 | 0.000 | 1/5 (mean 0.009 vs 0.000) | 0.062, 0.297, 0.141, 0.062, 0.250 | 0/5 (mean 0.009 vs 0.163) | 64.0 (64.0) | fail |
| contact_collision | 0.000, 0.000, 0.047, 0.000, 0.062 | 0.145 | 0/5 (mean 0.022 vs 0.145) | 0.000, 0.000, 0.000, 0.000, 0.000 | 2/5 (mean 0.022 vs 0.000) | 64.0 (40.2) | fail |
| env_womb_rigid | 0.000, 0.000, 0.000, 0.000, 0.000 | 1.000 | 0/5 (mean 0.000 vs 1.000) | 1.000, 1.000, 1.000, 1.000, 1.000 | 0/5 (mean 0.000 vs 1.000) | 64.0 (63.8) | fail |
| env_bed | 0.203, 0.234, 0.047, 0.250, 0.156 | 0.560 | 0/5 (mean 0.178 vs 0.560) | 0.000, 0.016, 0.000, 0.000, 0.297 | 4/5 (mean 0.178 vs 0.062) | 64.0 (64.0) | fail |
| env_bed_g25 | 0.156, 0.625, 0.359, 0.188, 0.203 | 0.738 | 0/5 (mean 0.306 vs 0.738) | 0.062, 0.141, 0.156, 0.016, 0.359 | 4/5 (mean 0.306 vs 0.147) | 64.0 (64.0) | fail |
| env_open | 0.172, 0.109, 0.000, 0.203, 0.188 | 0.182 | 1/5 (mean 0.134 vs 0.182) | 0.000, 0.094, 0.125, 0.000, 0.250 | 3/5 (mean 0.134 vs 0.094) | 64.0 (39.0) | fail |
| no_twitches | 0.000, 0.047, 0.000, 0.031, 0.031 | 0.000 | 3/5 (mean 0.022 vs 0.000) | 0.047, 0.047, 0.047, 0.078, 0.250 | 0/5 (mean 0.022 vs 0.094) | 64.0 (64.0) | fail |
| no_weak_early_muscle | 0.016, 0.000, 0.031, 0.016, 0.031 | 0.003 | 3/5 (mean 0.019 vs 0.003) | 0.031, 0.094, 0.078, 0.062, 0.391 | 0/5 (mean 0.019 vs 0.131) | 64.0 (64.0) | fail |
| pairing_shuffle_joint | 0.016, 0.000, 0.047, 0.031, 0.016 | 0.000 | 4/5 (mean 0.022 vs 0.000) | 0.062, 0.297, 0.141, 0.062, 0.250 | 0/5 (mean 0.022 vs 0.163) | 64.0 (64.0) | fail |

Joint map scored on its touch weights alone: 0.000, 0.000, 0.047, 0.000, 0.031; null 95th pct. mean 0.003; beats null 2/5.

**Homeostasis and the gate.**

- **Units winning on touch steps.** In every continuous-womb run all 64 units won on touch steps,
  and all 64 on at least 1% of them. In the S1 collision womb and in open, all 64 won at least
  once, but only 37–41 on at least 1%.
- **The gate barely gates in the continuous womb.** It was open on 99.5% of the 50,000 womb steps,
  because the drifting back rarely sits at its running mean, and on about 54% of wave-phase steps.
- **Elsewhere it is mostly shut.** It was open on 25.6% of bed steps, 3.2% in the collision womb
  and 2.4% in open.

**Paired comparisons:**

Each run's probe is matched to its own contact statistics, so its null differs between environments; the comparable quantity is the margin over the run's own null (single-part fraction minus null 95th percentile). Raw fractions are shown for completeness.

| Comparison | Margin: A wins (paired seeds) | Mean margin A | Mean margin B | A beats B on margin | Raw: A wins | Raw means A / B |
|---|---|---|---|---|---|---|
| womb vs bed (gravity 4.0) | 5/5 | +0.034 | -0.382 | yes | 0/5 | 0.034 / 0.178 |
| womb vs bed (gravity 2.5) | 5/5 | +0.034 | -0.432 | yes | 0/5 | 0.034 / 0.306 |
| womb vs open | 5/5 | +0.034 | -0.047 | yes | 1/5 | 0.034 / 0.134 |
| soft womb vs rigid womb | 5/5 | +0.034 | -1.000 | yes | 4/5 | 0.034 / 0.000 |
| continuous contact vs collision (S1 world) | 5/5 | +0.034 | -0.123 | yes | 2/5 | 0.034 / 0.022 |
| protomap on vs off | 3/5 | +0.034 | +0.009 | no | 3/5 | 0.034 / 0.013 |
| split maps vs joint map | 3/5 | +0.034 | +0.009 | no | 3/5 | 0.034 / 0.009 |
| twitches vs matched continuous movement | 3/5 | +0.034 | +0.022 | no | 3/5 | 0.034 / 0.022 |
| weak early muscle vs strong | 3/5 | +0.034 | +0.015 | no | 3/5 | 0.034 / 0.019 |
| touch-position pairing vs shuffled (joint map) | 0/5 | +0.009 | +0.022 | no | 0/5 | 0.009 / 0.022 |

How to read the comparisons:

- **Rigid womb.** Its probe is uninformative: binary rigid contact makes the matched pressure
  0.995 for five regions and 0.075 for the head, and its null is 1.000. Soft vs rigid cannot be
  judged from it.
- **Pairing.** On the joint map, shuffling the touch–position pairing did not lower selectivity
  (0/5).
- **Protomap, split maps, twitches, weak early muscle.** None of these changed selectivity
  reliably (3/5 each).

**Post-hoc sensitivity analysis** (`scripts/stage0_probe_sensitivity.py`; one run-wide pressure
and patch size, the run's pooled medians, for every region; re-scored from the saved maps; *not a
pass rule*):

| Condition | Patch / pressure (run-wide) | Single-part fraction, seeds | Null 95th pct., seeds | Beats null | Waves-only, seeds | Final beats waves-only |
|---|---|---|---|---|---|---|
| FULL | 3 / 0.325 | 0.109, 0.188, 0.172, 0.109, 0.219 | 0.063, 0.125, 0.079, 0.047, 0.078 | 5/5 (mean 0.159 vs 0.078; pass) | 0.000, 0.047, 0.125, 0.000, 0.016 | 5/5 (pass) |
| no_touch_protomap | 3 / 0.325 | 0.172, 0.203, 0.156, 0.156, 0.266 | 0.062, 0.109, 0.047, 0.048, 0.094 | 5/5 (mean 0.191 vs 0.072; pass) | — | — |
| contact_collision | 1 / 0.085 | 0.000, 0.000, 0.000, 0.109, 0.000 | 0.157, 0.156, 0.219, 0.204, 0.002 | 0/5 (mean 0.022 vs 0.147; fail) | 0.000, 0.000, 0.125, 0.000, 0.000 | 1/5 (fail) |
| env_womb_rigid | 3 / 0.995 | 0.891, 1.000, 1.000, 1.000, 0.984 | 0.079, 1.000, 0.502, 1.000, 0.376 | 3/5 (mean 0.975 vs 0.591; fail) | 0.000, 0.000, 0.000, 0.000, 0.000 | 5/5 (pass) |
| env_bed | 6 / 0.505 | 0.000, 0.000, 0.000, 0.000, 0.047 | 0.078, 0.080, 0.095, 0.048, 0.048 | 0/5 (mean 0.009 vs 0.070; fail) | 0.000, 0.000, 0.000, 0.000, 0.000 | 1/5 (fail) |
| env_bed_g25 | 6 / 0.505 | 0.000, 0.000, 0.000, 0.000, 0.031 | 0.062, 0.141, 0.078, 0.079, 0.062 | 0/5 (mean 0.006 vs 0.085; fail) | 0.000, 0.000, 0.000, 0.000, 0.000 | 1/5 (fail) |
| env_open | 2 / 0.095 | 0.406, 0.000, 0.062, 0.094, 0.266 | 0.235, 0.328, 0.252, 0.220, 0.204 | 2/5 (mean 0.166 vs 0.248; fail) | 0.031, 0.016, 0.312, 0.000, 0.141 | 3/5 (fail) |
| no_twitches | 3 / 0.325 | 0.141, 0.125, 0.234, 0.188, 0.203 | 0.078, 0.141, 0.095, 0.078, 0.078 | 4/5 (mean 0.178 vs 0.094; pass) | 0.000, 0.047, 0.156, 0.000, 0.016 | 5/5 (pass) |
| no_weak_early_muscle | 3 / 0.325 | 0.125, 0.062, 0.172, 0.172, 0.203 | 0.062, 0.078, 0.048, 0.062, 0.047 | 4/5 (mean 0.147 vs 0.060; pass) | 0.000, 0.047, 0.141, 0.000, 0.016 | 5/5 (pass) |

| Margin comparison (run-wide probe) | A wins | Mean margin A | Mean margin B | A beats B |
|---|---|---|---|---|
| FULL vs env_bed | 5/5 | +0.081 | -0.060 | yes |
| FULL vs env_bed_g25 | 5/5 | +0.081 | -0.078 | yes |
| FULL vs env_open | 4/5 | +0.081 | -0.082 | yes |
| FULL vs env_womb_rigid | 2/5 | +0.081 | +0.384 | no |
| FULL vs contact_collision | 5/5 | +0.081 | -0.126 | yes |
| FULL vs no_touch_protomap | 0/5 | +0.081 | +0.119 | no |

Under this probe:

- **FULL** beats its null and the waves-only map in 5 of 5 seeds.
- **The womb map without the protomap** does as well or better (0.191 vs 0.159). The waves do not
  help, and in 0 of 5 seeds is FULL's margin above the protomap-off margin.
- **The womb beats bed, open and the collision womb**, as under the declared probe.
- **The rigid womb** saturates under both probes.

### Contact statistics in the held-out runs

| Condition | Touch % (without torso) | dp corr within / across | Episode mean / median | Twitches touching % / share on moving limb |
|---|---|---|---|---|
| FULL | 99.8 (55.3) | 0.203 / 0.012 | 138 / 14 | 33 / 0.92 |
| no_touch_protomap | 99.8 (55.3) | 0.203 / 0.012 | 138 / 14 | 33 / 0.92 |
| body_map_joint | 99.8 (55.3) | 0.203 / 0.012 | 138 / 14 | 33 / 0.92 |
| contact_collision | 3.3 (3.3) | 0.061 / 0.038 | 7 / 5 | 0 / 0.59 |
| env_womb_rigid | 100.0 (63.3) | 0.167 / 0.005 | 182 / 12 | 18 / 1.00 |
| env_bed | 100.0 (2.9) | 0.271 / 0.068 | 689 / 8 | 2 / 0.71 |
| env_bed_g25 | 100.0 (2.9) | 0.254 / 0.069 | 455 / 6 | 2 / 0.72 |
| env_open | 2.5 (2.5) | 0.244 / 0.068 | 7 / 6 | 0 / 0.72 |
| no_twitches | 99.8 (54.9) | 0.204 / 0.013 | 156 / 15 | 17 / 0.32 |
| no_weak_early_muscle | 99.8 (58.7) | 0.204 / 0.014 | 103 / 12 | 37 / 0.94 |
| pairing_shuffle_joint | 99.8 (55.3) | 0.203 / 0.012 | 138 / 14 | 33 / 0.92 |

These match the calibration statistics of Part 2. The share of touching twitches is lower without
twitches, because continuous movement has few single-joint onsets.

### S4: forward model and twin

Gain = (twin error − action error) / twin error. Self-generated onsets have a motor command in the
last 3 steps; drift-only onsets do not.

| Condition | Self-generated onsets (drift-only) | Touch gain h1 / h3 / h10 | Touch gain > 0 (seeds) | Proprio gain h1 / h3 / h10 | All-steps touch / proprio gain h1 | S4 bar (touch, h1) |
|---|---|---|---|---|---|---|
| FULL | 1421 (714) | 0.005 / 0.006 / 0.000 | 5/5 | 0.070 / 0.063 / 0.011 | 0.003 / 0.035 | **pass** |
| no_efference_copy | 1421 (714) | 0.000 / 0.000 / 0.000 | 0/5 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 | fail |
| efference_shuffle | 1421 (714) | -0.000 / 0.000 / 0.013 | 0/5 | 0.000 / 0.001 / 0.003 | 0.000 / 0.000 | fail |
| no_proprio | 1421 (714) | 0.010 / 0.012 / 0.009 | 5/5 | 0.000 / 0.000 / 0.000 | 0.007 / 0.000 | **pass** |
| contact_collision | 349 (25) | 0.000 / 0.001 / 0.003 | 5/5 | 0.218 / 0.242 / 0.103 | 0.000 / 0.166 | **pass** |
| env_bed | 233 (8) | 0.000 / 0.002 / 0.010 | 5/5 | 0.185 / 0.172 / 0.044 | -0.000 / 0.057 | **pass** |
| no_touch_protomap | 1421 (714) | 0.004 / 0.006 / 0.001 | 5/5 | 0.065 / 0.059 / 0.011 | 0.003 / 0.032 | **pass** |

The new bar is met: the action model predicts touch better than the twin at self-generated
contact onsets in 5 of 5 seeds. The effect is small: 0.5% at horizon 1, 0.0% at horizon 10. It
vanishes with the efference copy removed or shuffled. The gain is still mainly proprioceptive
(7.0% at horizon 1).

### S5: attribution

Thresholds `configs/stage0/attribution_balanced.yaml`; sessions of 8,000 steps; self and external
events subsampled to equal numbers.

| Condition | AUC overall, seeds | Mean | passive_movement | delayed_feedback | omitted_contact | external_touch | mixed | ECE (base rate) | Balanced events per class |
|---|---|---|---|---|---|---|---|---|---|
| FULL | 0.635, 0.682, 0.729, 0.645, 0.775 | 0.693 | 0.764 | 0.702 | 0.556 | 0.646 | 0.572 | 0.153 (0.50) | 87 |
| no_efference_copy | 0.500, 0.500, 0.500, 0.500, 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.239 (0.50) | 87 |
| efference_shuffle | 0.553, 0.489, 0.486, 0.546, 0.587 | 0.532 | 0.556 | 0.518 | 0.552 | 0.504 | 0.606 | 0.225 (0.50) | 87 |
| no_proprio | 0.737, 0.713, 0.745, 0.637, 0.743 | 0.715 | 0.720 | 0.609 | 0.623 | 0.663 | 0.611 | 0.111 (0.50) | 87 |

Touch match in FULL sessions: self-touch 3.63 receptors at 0.114; external touch 3.94 receptors at 0.085. Unbalanced base rate 0.886.

Events per session (FULL, mean): self_contact 533, own_movement 147, external_touch 56, passive_movement 31, mixed 26, delayed_feedback 186, omitted_contact 46

How to read this:

- **The AUC does not come only from passive displacement.** Delayed feedback 0.702, external
  touch 0.646, mixed 0.572 and omitted contact 0.556 are all above chance.
- **Removing proprioception again raises it** (0.715).
- **Calibration error** is 0.153 at a 50% base rate. The unbalanced sessions are 88.6% self.

### Orienting readout

| Condition | Self cheek | External cheek | Gap (external - self) |
|---|---|---|---|
| FULL | 0.114 | 0.066 | -0.048 |
| no_efference_copy | 0.120 | 0.066 | -0.054 |
| efference_shuffle | 0.119 | 0.065 | -0.054 |
| no_proprio | 0.097 | 0.064 | -0.033 |

Orienting check: FULL gap -0.048 (external below self); with `efference_copy=False` -0.054. The difference persists without the efference copy -> **failed**.

Why this counts as a failure:

- **No discrimination behind the attenuation.** In FULL, `p_self` on self-cheek steps (0.251)
  equals that on external-cheek steps (0.254).
- **The gap comes from the stimulus.** The negative gap reflects external touches being slightly
  weaker than self-touch after matching (0.085 vs 0.114).
- **It persists without the efference copy** (−0.054).

So there is no learned discrimination, and the check fails. It was not tuned.

### Runtime

| Condition | Wall s per 1,000 steps | Wall s per run |
|---|---|---|
| FULL | 2.48 | 139 |
| body_map_joint | 2.32 | 131 |
| contact_collision | 1.96 | 110 |
| efference_shuffle | 2.22 | 123 |
| env_bed | 2.02 | 112 |
| env_bed_g25 | 2.00 | 111 |
| env_open | 1.74 | 97 |
| env_womb_rigid | 2.61 | 149 |
| no_efference_copy | 2.31 | 128 |
| no_proprio | 1.89 | 104 |
| no_touch_protomap | 2.38 | 134 |
| no_twitches | 2.37 | 134 |
| no_weak_early_muscle | 2.40 | 136 |
| pairing_shuffle_joint | 2.36 | 133 |

### Where this leaves Stage 0

- **S3 fails under the declared protocol.** The S1 revision made the womb's touch structured, and
  for the first time it supports above-null touch selectivity that the other environments do not.
  The protomap's added value is not shown.
- **The open question is the probe.** If a region-uniform matched probe is adopted, it should be
  declared, validated on ground-truth maps (`test_probe_separates_ground_truth_maps`), checked on
  calibration seeds, and judged on fresh held-out seeds (for example 6–10). Seeds 1–5 have now
  seen it post hoc.
- **S6 and S7 stay parked.** S6 waits on the user.
