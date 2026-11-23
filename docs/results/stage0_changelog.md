# Stage 0 change log: world and model changes made after seeing results

Every change to the world, the learner or a probe that was made after some result had been seen,
with its reason. New entries go at the bottom, and targets are declared here **before** the runs
that check them.

## How the history was reconstructed (entries 1–16)

Everything up to the S3.5 baseline (commit after `497c0e1`) was developed in one session on
2026-11-18 and only S0–S2 were committed. The entries below come from three sources, named in
the *Evidence* column:

- **git** — the commits `5661ef8` and `497c0e1`;
- **snapshot** — working-tree snapshots that a security hook wrote at the start of each turn
  (dangling commits titled "security-guidance turn baseline"; they hold tracked files only, so
  new, untracked modules such as `body_map.py` are not in them): `90b2c65` 18:30, `0af12e7`
  18:42, `d78e533` 18:44, `803839a` 19:04, `36a01fa` 19:16, `da524b5` 19:25;
- **runs** — the `config.yaml` saved with every run in `runs/`.

Grids that still exist, in time order: `s1` (S1 contact check, seeds 1–3, 10,000 steps, ended
18:33), `cal_bm` (body-map calibration, seeds 101–103, ended 19:04), `cal_bm2` (repeat with the
new probe width, ended 19:16), `cal_s5` (attribution thresholds, seeds 101–103, ended 19:20) and
`s35` (held-out, seeds 1–5, 19:21–19:25). Earlier runs, including the first S3.5 grid, were
overwritten. Where an old value or the result that prompted a change is not in any of these
sources, the entry says so.

**Seed hygiene.** The `s1` grid ran on seeds 1–3, which are held-out seeds. The world was tuned
during S1 (entries 2–4, 9, 10) on runs that no longer exist, so it cannot be shown that those
changes were fitted only on calibration seeds.

## Entries

| # | Change | Old → new | When (evidence) | What had been seen | Reason given |
|---|---|---|---|---|---|
| 1 | Clock: quiet/wake branch by error diffusion (a low-discrepancy sequence with a random phase) | random branch → error diffusion | before 18:34 (git `497c0e1`, `clock.py` docstring) | state-share test over short runs | so state shares hold over short runs too |
| 2 | Bed gravity | 2.5 → 4.0 | before 18:30 (earliest snapshot already has 4.0; 2.5 is not in any record) | womb vs bed contact came out close | none from physics. **This tunes the control.** Section 0 of the review asks for either a physical justification or both values; see `stage0_s35.md`, "Womb vs bed at both bed-gravity values" |
| 3 | Supine bed | floor at `y = 7.4` with in-plane gravity 4.0 → the support is the plane itself: in-plane gravity 0, Coulomb friction `support_friction = 0.5 x 4.0 = 2.0` | 18:30 → 18:34 (snapshot `90b2c65` vs git `497c0e1`) | S1 runs | the planar body is seen from the front, so a newborn in bed lies on the plane, open above |
| 4 | Receptor threshold | none → pressure below 0.05 reads as no touch | before 18:30 (snapshot) | S1 runs | not recorded (the yaml comment only describes it). It removes light pressure; see entry 18 |
| 5 | Head skin: rim-point receptors → capsule overlap at the rim | each rim receptor had a sensitivity radius `head_rho` = 0.35 → one contact per touching segment, at the rim point facing it, from the true head–capsule overlap, spread over nearby rim receptors with width `head_rho` = 0.5 | 18:44 → 19:04 (snapshots; `contacts.py` diff) | phantom face touches: rim receptors fired before skin met skin | "nothing fires before skin meets skin" |
| 6 | Touch normalisation (variance-floor bug) | `var_floor.touch` 0.0025 → 1e-6; per the module docstring, one pooled running variance per modality instead of a variance per channel | 18:44 → 19:04 (snapshots; `frontends.py` was untracked, so its old code is not recoverable) | rarely touched receptors inflated by their own tiny variance | "a rarely-touched receptor keeps its true relative scale"; "floors only guard against 0; the clip bounds rare channels" |
| 7 | Usage homeostasis | `lambda_usage` 100 → 4 | 19:04 → 19:16 (snapshots) | `cal_bm` (λ ∈ {0, 4, 20}), earlier S3 runs | "100 turns learning into round-robin" |
| 8 | Probe response width | the model's drive width (`drive_sigma2` = 2.0) → `sigma2 = 0.5 x median d2` of the real-label stimuli | between `cal_bm` and `cal_bm2` (19:04 → 19:16; run configs) | `cal_bm`: no setting above the null | a fixed width saturates; the scale-free width passes a region-tuned ground-truth map and rejects random and cross-region maps (`test_body_map.py`) |
| 9 | Roomier ellipse | not recorded → axes (6.0, 8.8) | before 18:30 (snapshot) | S1 runs | "rest posture clears it by ~0.37" |
| 10 | Weaker buoyancy | not recorded → womb in-plane gravity 0.15 | before 18:30 (snapshot) | S1 runs | buoyancy-like gravity in fluid |
| 11 | Body-map defaults set to a "calibrated" point, then reverted | 19:16: `eta0` 0.2, `radius` [1.0, 0.1], `touch_weight` 2.0, λ 4 ("calibrated on seeds 101-103") → before 19:21: `eta0` 0.05, `radius` [3.0, 0.7], `touch_weight` 1.0, λ 4 | snapshots `36a01fa`, `da524b5`; `s35` run configs | `cal_bm2`: all 54 settings at a single-part fraction of 0 | there was no best point (all settings tie at 0), so the guide defaults were kept with λ = 4 |
| 12 | Learning rule differs between calibration and held-out | calibration grids: `lateral_dynamics: true` (E/I settling replaces the Gaussian neighbourhood) → held-out grid: `lateral_dynamics: false` (S3 Gaussian path), by `--set` | run configs | — | not recorded. Consequence: `radius` was inert in both calibration grids (all 162 radius-collapsed groups bit-identical; with the current code radius changes the weights only with lateral dynamics off), so calibration tested 18 distinct settings, none on the held-out learning rule |
| 13 | S6 inhibition schedule | `g_I` [0.5, 2.0] → [0.5, 4.0], `tau_I` [8, 2] → [8, 1] | 19:16 → 19:25 (snapshots) | `stage0_ei_sweep.md` (synthetic input) | chosen from the E/I sweep. S6 is parked |
| 14 | Attribution thresholds refitted by likelihood | defaults → `tau_E` −43.6, `s_E` 21.0, `tau_R` 3.08, `s_R` 0.78 (`configs/stage0/calibrated.yaml`) | `cal_s5`, 19:20 | calibration sessions (73% self events) | Youden J on calibration events. To be dropped (review section 4) |
| 15 | Periodic probes in the held-out grid only | `probes.every` 0 → 10000, by `--set` | `s35` run configs | — | progress curves; behaviour-neutral for the final probe |
| 16 | Park S6 and S7 | `lateral_dynamics`, `waves`, `visual_plasticity` default `true` → `false` | baseline commit (this file's first version) | `stage0_s35.md` | review section 0: S6's lateral dynamics change the body-map update, so its curves mean nothing on a map with no selectivity; S7 waits for S6.5. The held-out grid already ran with `lateral_dynamics: false`, and the visual modules are not wired into `Stage0Agent`, so the flags change no baseline result |

## Declared before the S1 revision (review section 1)

Entries from here on are written before the runs that check them.

| # | Declaration | Status |
|---|---|---|
| 17 | **Contact-statistics targets** for the new default `contact_model: continuous` in `womb`, measured over whole runs on calibration seeds 101–103 before any learning run: (a) some touch on at least 50% of womb steps; (b) the mean correlation of pressure changes between receptor pairs within a body region is at least twice the mean across regions. Logged for every environment and for `contact_model: collision`, with duty cycle per region and contact-episode length; reported, not targeted, for the other environments | declared |
| 18 | **Threshold rule.** Light graded wall pressure is the main womb signal, so the receptor threshold must not remove it: a limb resting on the wall under its own passive tone must read above threshold | declared |
| 19 | **Diagnosis: why tightening the ellipse barely changed touch** (`scripts/stage0_contact_diagnostics.py`, collision model, seeds 101–103, 20,000 steps, ellipse axes × scale). Both suspects are confirmed. (1) *Threshold:* at scale 0.9 the limbs rest on the wall on 93% of steps (100% with the motor silent), but the receptors report touch on 2.8%, because 97% of wall contacts are below the 0.05 threshold (median peak wall pressure 0.007). The collision wall (stiffness 6.0) is about 20 times stiffer than the passive tone (0.3) holding a limb against it, so a resting limb indents it by a few thousandths. (2) *Fixed trunk:* the head and torso never touch the wall at scale ≥ 0.9; at 0.8 the head is pinned into the wall at pressure 1.0 on every step, which carries no information | measured |
| 20 | **`contact_model: continuous` (design, declared before any run of it).** (a) A softer wall (`contact.wall_k`) with a pressure scale (`contact.full_depth`) at which a limb resting under its passive tone reads above threshold. (b) The ellipse tightens linearly with age (`contact.cramp`: axes × 1.0 at 24 weeks, the S1 room, to a smaller scale near 40 weeks). (c) The trunk stays fixed and the wall moves around it instead: its centre and rotation drift as slow Ornstein–Uhlenbeck processes (τ = 500 steps = 10 s), so contact patches shift slowly. (d) Out-of-plane wall on the back and buttocks: the planar body has no back, so the 6 torso receptors stand for the trunk surface against the out-of-plane wall. Its indentation grows with age and drifts (offset, roll, pitch). In bed, the mattress presses the back with a constant indentation, so out-of-plane contact exists in both and the womb–bed comparison does not confound it; `open` has none. (e) Skin mechanics: in every environment, pressure spreads over the receptors of the same segment (Gaussian in distance along the segment, never across a joint). `contact_model: collision` keeps today's world unchanged in every environment | declared |
| 21 | **Selection rule for the world fit** (declared before the fit grid). Candidates: `contact.cramp` end scale × `contact.wall_k`, on calibration seeds 101–103 only, whole 50,000-step runs, learners off (they never move the body). Keep the settings that (i) meet targets (a) and (b) of entry 17 on every calibration seed and on the mean; (ii) meet rule 18 (median wall pressure of a motor-silent body in contact above 0.05); (iii) keep pressure graded: at most 20% of in-contact wall receptor-steps saturated at 1. Among those, take the loosest wall (largest end scale), then the stiffest. Everything else is declared, not fitted. Also reported, not targeted: the share of the pressure change on the moving limb in the 3 steps after a single-joint twitch onset (expected above 50%) | declared |
| 22 | **Implementation changes from smoke tests** (seed 101 only, 10,000 steps, before the fit grid). (1) Arms never registered on the wall even when resting on it: the elbow has no receptor (the nearest sit 0.3 and 0.64 units away), so wall indentation is now sampled at 9 points along each limb segment and spread to that segment's receptors (`contact.wall_points`). (2) The OU drift jittered every step, and its common-mode change swamped twitch-driven change, so the OU path is low-passed (`contact.drift.smooth_steps` = 50, i.e. 1 s). (3) Twitch locality is measured as the excess change over the window just before the onset, among twitches that change touch on the moving limb; the first version summed raw change, mostly background drift. (4) **Amendment to entry 21 (i):** the out-of-plane back alone gives touch on 100% of womb steps, so target (a) is also required with the 6 torso receptors left out, so that the limbs and head carry it | declared before the fit grid |
