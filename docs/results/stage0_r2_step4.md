# Revision 2, step 4: calibration runs re-run in a clean venv

**Run.** Commit `40da7c7` (clean tree), CPython 3.11.18 on Linux, project `.venv` (numpy 1.26.4,
scipy 1.16.3, PyYAML 6.0.4, user site off, BLAS one thread). 153 of 153 tests pass in this venv.
Grid (change log 40): FULL and `no_receptor_adaptation`, calibration seeds 101–103, rung R1
(5.76 M steps a run), learners off:

```
.venv/bin/python scripts/stage0_ablation.py --conditions FULL no_receptor_adaptation --seeds calibration \
  --rung R1 --out runs/r2_step4 --jobs 6 --set '{"body_map": false, "forward_model": false,
  "attribution": false, "params": {"interventions": {"session_steps": 0}, "log": {"receptor_output": true}}}'
.venv/bin/python scripts/stage0_r2_step4.py --grid runs/r2_step4 --out runs/r2_step4/step4.json
```

Six runs on 4 cores took 5.0–5.1 h each (3.16–3.19 ms per step under 1.5× oversubscription).
These outputs replace nothing on Charith's machine. Linux and Windows builds of the same numpy can
differ at float64 rounding, so they need not be byte-identical with the local `runs/r2_step4`.
Nothing below is frozen. Entry 40 allows only the named refits, and entry 43 leaves the choice
of L to Charith.

## Targets T1–T7 (entry 40), FULL

| Target | 101 | 102 | 103 | Measured (101 / 102 / 103) | Bar |
|---|---|---|---|---|---|
| T1 states | miss | miss | miss | see below | shares ±3 pp, episode means ±20%, night ≥ 70% |
| T2 movement | met | met | met | every part met | — |
| T3 breathing | miss | met | met | share 44.1% / 38.4% / 34.4%; 0.799 Hz on all | 37 ± 5%, 0.8 Hz |
| T4 walking | miss | miss | met | 18.8% / 20.4% / 17.1% of daytime | 15 ± 3% |
| T5 space | met | met | met | s non-increasing, s(40) = 0.92 | — |
| T6 contact | met | met | met | touch 99.9%; 72.2–72.3% without torso; within/across 26–28× | ≥ 50%, ≥ 50%, ≥ 2× |
| T7 adaptation | miss | miss | miss | 13.4% / 12.7% / 12.9% of still steps | ≥ 90% |

**T1, which part misses.** Each seed misses on one part only. Seed 101: late active sleep share
63.5%, 3.5 pp over 60% (every episode mean is within ±20%; night 84%). Seed 102: wake-like time
at night is 57.6%, below 70% (shares and episode means are within the bars). Seed 103: the late
active-sleep episode mean is 46.6 min against 60 (−22%). Each R1 regime holds about 16 h of
simulated time, so about 15–20 episodes of each state, and misses of this size are plausibly
sampling noise (not tested). Entry 40's refit (T1 episode means) is open.

**T4** is above 15% on all three seeds (mean 18.8%), which suggests a bias and not only noise.
The named refit is the walking off-duration.

**T7** misses by a wide margin, and no refit is named for it. On still, non-breathing steps the six
torso receptors report a median of 0.09–0.11 each in seed 101. Each is below 0.1 on 45–57% of
those steps, and all six together on only 14%. Walking does not explain it (14.3% with walking
steps removed too). The output rises with age as the womb tightens. In seed 101 the all-six
share falls from 49% in week 24 to 2% in week 39, and the median torso output rises from
0.06–0.08 to 0.12–0.13. The sustained term 0.15·min(p, ã) alone exceeds 0.1 once the
resting torso pressure is above about 0.67. The bar of entry 40 assumed a resting pressure
of about 0.5.

## Contact statistics (entry 36)

| Run | Physical touch / without torso / ratio | Receptor touch / without torso / ratio |
|---|---|---|
| FULL 101 | 99.9% / 72.2% / 26.4× | 99.7% / 69.8% / 16.6× |
| FULL 102 | 99.9% / 72.3% / 25.8× | 99.7% / 70.1% / 16.6× |
| FULL 103 | 99.9% / 72.3% / 27.6× | 99.6% / 70.2% / 18.2× |
| `no_receptor_adaptation` | identical physical values; receptor = physical | |

## The timing-shuffle delay L (entries 43–45)

* **(a) Declared rule.** The 99th percentile of physical contact-episode length, pooled over every
  receptor of the three FULL runs (1,097,333 episodes, 0.47% censored), is 2,290 steps, so
  **L(a) = 2,300**. Completed episodes only: 1,625. By region: head 32, left arm 902, right arm
  424, left leg 1,070, right leg 773, torso 30,000 (the whole segment, a torso resting on the
  wall). The pooled value is not near 30,000, as entry 43 expected, because limb episodes far
  outnumber torso episodes.
* **(b) Receptor-output rule, raw.** Pooled: **L(b) = 100** (raw lag 0). Every limb region and the
  head: 100. **Torso: 2,000** (raw 1,970). C(0) = 0.095, and the smoothed curve stays near 0.02
  out to about 2,000 lags. The torso settles, so entry 45's fallback is not triggered.
* **Rhythm-free (entry 45 ii).** Pooled 100. Every region 100 except the torso, 200 (raw 111). The
  rhythms explain little of the change variance (R²: torso 4.7%, legs 7.0–7.5%, arms 0.8%, head
  0.2%). **Torso with breathing alone removed (iii):** 200 (R² 4.6%).

Entry 43 leaves the choice to Charith. L(a) is 2,300. L(b) is 100 pooled, and 2,000 if the torso's
raw value is used for every channel.

## Movement-to-contact latency (entry 38)

Median 23, 23 and 22 steps for seeds 101, 102 and 103. This is the value that entry 38
freezes at step 4 for `anticipation.latency`.

## T7 fix: re-run after change log 48 (entry 49)

Commit `0359e26` (clean tree), same venv and command as above, FULL only, output `runs/r2_t7`
(3 runs on 4 cores, 3.3 h each). The receptor has a 30 s slow baseline for its sustained term
and a 0.5 s fast stage.

| Target | 101 | 102 | 103 |
|---|---|---|---|
| **T7 adaptation** | **met, 99.3%** | **met, 99.3%** | **met, 99.3%** |
| T2, T5, T6 | met | met | met |
| T1, T3, T4 | unchanged from above (same values to the last digit; the change is downstream of the world schedule) | | |

Physical contact is identical to the entry-47 runs (touch 99.9%, 72.2–72.3% without torso,
ratio 26–28×). Receptor output now reports touch on 67–69% of steps (43% without the torso),
down from 99.6–99.7% (70%). Sustained contact of the limbs on the wall now fades below threshold
over the slow time constant. This is not a target, but the learners will see it from now on.

Ablation (pilot, one segment per week, 480,000 steps, seeds 101–103): `no_receptor_slow_adaptation`
gives T7 44.0%, 45.7%, 46.2%, against 99.2–99.5% for FULL in the same pilot. The slow baseline
earns its place.

The receptor-output L(b) changes because the output changed. Pooled it is 100, and every limb
region and the head are 100. The raw torso value is now 10,900, which settles. With the rhythms
removed, the torso is 100. L(a), from physical contact, is unchanged at 2,300. The choice of L is
still Charith's. Latency medians are unchanged at 23, 23 and 22.

## Noise check on seeds 104–106 (entries 50–51)

Commit `f452ff0`, FULL, R1, learners off, new calibration seeds 104–106 (`runs/r2_extra`, 3.3 h
each). Seeds 101–103 come from `runs/r2_t7`, whose schedule values are identical to entry 47.
`timing_shuffle.L` is frozen at 100.

| Seed | T1 | T2 | T3 share | T4 share | T5 | T6 | T7 |
|---|---|---|---|---|---|---|---|
| 101 | miss (shares) | met | 44.1% miss | 18.8% miss | met | met | 99.3% |
| 102 | miss (night) | met | 38.4% | 20.4% miss | met | met | 99.3% |
| 103 | miss (episodes) | met | 34.4% | 17.1% | met | met | 99.3% |
| 104 | miss (shares, episodes) | **miss** | 30.7% miss | 14.5% | met | met | 99.3% |
| 105 | met | met | 37.9% | 10.0% miss | met | met | 99.3% |
| 106 | miss (shares) | met | 35.9% | 13.3% | met | met | 99.2% |

**Six-seed means (the entry-50 rule)**

* **T1 shares:** early active sleep 42.3% / quiet 57.7%; late 58.9% / 30.6% / 10.6%. All are
  within ±3 pp.
* **T1 episode means:** 43.1, 57.9, 61.0, 43.7 and 28.5 min, against 42, 58, 60, 45 and 30. All
  are within ±20%.
* **T1 night:** 80.3% of wake-like time is at night (≥ 70%).
* **T3:** 36.9% (37 ± 5).
* **T4:** 15.7% (15 ± 3).

Every mean meets its bar, so under the rule the step-4 misses of T1, T3 and T4 are recorded as
sampling noise and nothing is refit. T4 was high on 101–103 and is low on 104–106 (seed 105 at
10.0%). The refit approved at first (off-duration × 1.31) would have pushed the mean to about
12%.

**T2 on seed 104**, which the rule did not cover, misses two parts. Movement presence in weeks
24–26 is 18.6% against f = 16.4% (2.2 pp, bar ±2), and presence rises slightly from the first age
bin to the second (15.10% → 15.42%). Every other part is met, and the other five seeds meet T2.
This is reported only. The named refit for T2 (the general-movement rate scale) has not been
applied.

**T2 follow-up (entry 52).** Over the six seeds, movement presence in weeks 24–26 averages 16.8%
(SD 1.2 pp) against 16.4%. Weeks 38–40 average 7.9% against 7.6%. The age-bin means fall steadily:
15.5, 13.5, 10.9 and 8.3%. Seed 104's second bin sits about 2 SD high. That is sampling noise,
not a bias, so nothing is refit.

## Step 5: exposure ladder with learners on (entries 53–54)

Commit `7babd6f`, FULL, calibration seeds 101–103, learners on, 3 runs in parallel on 4 cores.

* **R0** (`runs/r2_step5_R0`, complete): 2.7 min a run, 2.9 ms per step.
* **R1** (`runs/r2_step5_R1`, **partial**): the cloud machine restarted after 3.0 h and killed the
  runs at gestational week 33–34. By then they had done 129–132 of 192 segments and 10–11 of 16
  weekly probes. The runs cannot be resumed. Throughput was about 2.8–3.0 ms per step, so a full
  R1 run takes about 4.6 h here.

**Learning curve, R1, weeks 25–34** (single-part fraction of the touch map at each weekly probe;
mean of 3 seeds, null 95th percentile in brackets): 0.30 (0.11), 0.22 (0.18), 0.06 (0.04),
0.09 (0.09), 0.20 (0.13), 0.23 (0.12), 0.12 (0.06), 0.06 (0.03), 0.06 (0.02), 0.12 (0.06). Seeds
beating their null at each probe: 3, 1, 1, 0, 1, 2, 1, 2, 3, 2 of 3. The curve does not rise
steadily with experience over these weeks. R0 (16 probes, weeks 24–40) shows the same: means
0.00–0.23, with 0–3 seeds beating the null.

**Projected held-out grid** (entry 39: 120 runs; overnight rule ≤ 12 h with a 20% margin) on this
4-core machine:

| Rung | Grid time |
|---|---|
| R0 | about 1.8 h (meets the rule) |
| R1 | about 150 h |
| R2 | about 530 h |

Only R0 meets the rule on this machine.

## Step 6: held-out grid at R0 (entries 55–56)

Group `r2` (6 conditions) × held-out seeds 201–220 at R0, learners on, commit `46b741f`, 120 runs in 1 h 36 min on 4 cores. Analysis: `scripts/stage0_r2_heldout.py --grid runs/r2_heldout_R0` (entry 38's rules). Single-part fraction of the touch map with the run-wide S3 probe; null = shuffled-label 95th percentile.

| Condition | Seeds beating null | Mean single-part | Mean null p95 | S3 (≥ 16/20 and mean) | FULL − condition, 95% CI | Verdict |
|---|---|---|---|---|---|---|
| FULL | 15/20 | 0.234 | 0.181 | **fail** (one seed short) | — | — |
| waves_only | 17/20 | 0.077 | 0.021 | pass | +0.156 [+0.113, +0.200], t p = 4e-7, W p = 4e-6 | **shown** |
| no_touch_protomap | 15/20 | 0.210 | 0.173 | fail | +0.023 [−0.006, +0.052], p = 0.11 | inconclusive |
| no_receptor_adaptation | 17/20 | 0.152 | 0.095 | pass | +0.081 [+0.031, +0.132], p = 0.003 | **shown** |
| no_maternal_day | 10/20 | 0.198 | 0.184 | fail | +0.036 [−0.024, +0.096], p = 0.23 | inconclusive |
| touch_timing_shuffle | 4/20 | 0.173 | 0.203 | fail | +0.060 [+0.019, +0.101], p = 0.006 | **shown** |

- **S3 fails for FULL by one seed** (15 of 20 against the bar of 16); the mean (0.234) beats the mean null (0.181). The per-region probe of revision 1 passes in 17 of 20.
- **The womb's contribution is shown:** FULL's touch map has 0.156 more single-part units than the waves-only map, three times the smallest difference that matters. Receptor adaptation (+0.081) and receptor timing (+0.060) also matter; the protomap and the maternal day are inconclusive.
- **Per-region selectivity** (mean single-part units per seed, FULL): left arm 4.9, torso 3.4, right arm 2.6, legs 2.1 each, **head 0**. No condition gives any unit preferring the face.
- **Anticipation** (d = 3): index by age bin 0.002, 0.143, 0.030, 0.172; mean per-seed slope +0.035 (one-sided p = 0.08); action − twin gap −0.003 (p = 0.88). Not shown. FULL, `waves_only` and `no_touch_protomap` give identical anticipation, as expected: those flags change only the touch map, not the forward model.
- **Learning curve** (FULL, single-part by week): 0.14 at week 24 to 0.235 at week 40, but the null rises too (0.10 to 0.18); seeds beating their null rise from 7 to 16 of 20 by the last week.
