# CHARITH Stage 0 (the womb): Claude Code guide

**For:** Claude Code, working on Charith's machine.

**Builds:** the Stage 0 learner and the grid womb proposed in `claude/stage0-womb-model-for-charith.md`. That note has the evidence and the reasons, so read it first. This guide covers three things:
- what to build;
- in what order;
- what "done" means for each step.

**Ships with:** nothing. Unlike the causal-core guide, there is no pre-built patch. Every module here is new.

**Language and dependencies:**
- Python 3.12, plus numpy, scipy and pyyaml, which are already in `pyproject.toml`.
- No torch, scikit-learn or Ollama inside the learner.

**Scope:**
- Sections S0–S10 build the grid version and accept it.
- S11 (MIMo as the second world) is specified only.

---

## 0. Read this first

### 0.1 What Stage 0 must produce

By "birth", one agent, trained only on its own experience, should show five things:
1. **Body map:** units tuned to single body parts, learned from anonymous receptor channels.
2. **Early forward model:**
   - it predicts its own sensations better when it knows its motor command;
   - it gives a three-way attribution: *self*, *external or unexplained*, or *uncertain*;
   - it keeps maturing after birth.
3. **Visual receptive fields** pre-tuned by internal waves, in the visual pathway only.
4. **Familiarity** with the caregiver's voice and with the native language's rhythm, measured separately.
5. **Maturation clocks:** one per sense, with inhibition, input gain and learning rate as separate dials.

Each of these is a hypothesis to test, not a result to force. If one fails, report it; don't tune until it passes.

### 0.2 Ground rules

1. **Orient first.**
   - Run `git status` and `git log --oneline -5`.
   - Ask Charith which repo the digital baby lives in. If there isn't one yet, work in `CharithL/Arc-agi-3-agent-` on a new branch `stage0-womb` from `main`, so the causal core stays importable for later stages.
   - Commit locally at each checkpoint. **Ask Charith before pushing.**
2. **The learner never sees the answers.** The following live in `Truth`, which only `world/` and `evaluator/` may use:
   - body-part labels;
   - contact sources;
   - intervention labels;
   - speaker and language ids;
   - transcripts.

   A test enforces this (S0).
3. **Biases, not pretrained knowledge.**
   - **Allowed:** receptor positions, body mechanics, a motor noise generator, a fixed auditory filterbank, locally connected sheets, random untrained projections and a maturation clock.
   - **Not allowed in the learner:** pretrained weights, embeddings, speech recognisers, tokenisers, audio encoders, or anything fitted to infant recordings.
4. **Online and local.**
   - Learners update one step at a time, in time order, from their own stream.
   - No batches, no backpropagation, and no peeking at future observations.
   - Error-driven rules are fine as long as each output's error is available at that output.
5. **Flags double as ablation conditions.**
   - There is one frozen `Stage0Config`, and every module has a flag.
   - Turning a flag off removes that contribution and nothing else. For example, `twitches=False` substitutes movement with a matched total budget, not a motionless body.
6. **Avoid the epiphenomenal trap (Path 3.5).** A component is done only when turning its flag off changes at least one metric. If nothing changes, it isn't integrated.
7. **Calibration isn't validation.** Thresholds and schedules are fitted on calibration seeds and judged on held-out seeds. Never tune on the curves you report.
8. **Determinism.** All randomness comes from one seed tree. The same seed gives byte-identical logs.
9. **Measure runtime; don't assume it.** Log wall time per 1,000 steps in every run.
10. **Two-stage acceptance for anything that uses the LLM caregiver.**
    - Run Ollama with the default model first, then the stronger local model.
    - Offline tests alone never close S8.
11. **No cloud keys are needed.** Never ask Charith to paste an API key.

### 0.3 Map

| Section | Builds | Depends on | LLM |
|---|---|---|---|
| S0 | Package, config and flags, seed tree, logs, the learner/evaluator boundary | none | no |
| S1 | Grid womb, body and senses, in four environments | S0 | no |
| S2 | Clock (age, sleep and wake states) and motor generator | S1 | no |
| S3 | Body map: competitive Hebbian learning with a three-factor gate | S2 | no |
| S3.5 | Integration checkpoint: womb vs. bed, first ablations | S3 | no |
| S4 | Forward model and its action-blind twin | S3.5 | no |
| S5 | Attribution and the intervention harness | S4 | no |
| S6 | Maturation: E/I dynamics per sense, three dials | S5 | no |
| S6.5 | Integration checkpoint: the full body loop | S6 | no |
| S7 | Internal waves and the visual map | S6.5 | no |
| S8 | Hearing: womb filter, filterbank, sound map, predictor, familiarity, live caregiver | S6.5 | yes (S8.4) |
| S9 | Retention and the birth transition | S7, S8 | no |
| S10 | Acceptance: ablation grid, seeds, report | S9 | yes |
| S11 | Specified only: MIMo v2 as the second world | S10 | — |

S7 and S8 can be built in either order once S6.5 passes.

**Test command:**

```bash
python -m pytest -q -p no:cacheprovider tests/baby
```

The existing suite must stay exactly as it is.

### 0.4 Layout

```text
src/charith/baby/
  caregiver/
    womb_talk.py        # S8.4: Ollama prompt for prenatal talk; text out, nothing in
  stage0/
    config.py           # Stage0Config (frozen dataclass), YAML loading, condition sets
    seeds.py            # seed tree
    types.py            # Observation, MotorCommand, Truth, AgentOutputs
    log.py              # RunLog: step chunks, events, metrics, checkpoints
    run.py              # the step loop (0.5)
    world/              # may use Truth
      body.py           # planar body: head, torso, four two-joint limbs
      womb.py           # environments: womb, womb_rigid, bed, open
      contacts.py       # skin receptors, pressure, self-contact
      sound.py          # heartbeat, noise, caregiver speech, womb filter
      birth.py          # S9: the transition schedule
    agent/              # CHARITH's own body-side parts; never imports world/ or evaluator/
      clock.py          # developmental age and state schedule
      motor.py          # twitches, wake movements, efference copy, matched-budget control
      spontaneous.py    # internal visual waves
      frontends.py      # causal normalisation, fixed filterbank, patches
    learner/            # never imports world/ or evaluator/
      body_map.py
      predictor.py      # forward model and action-blind twin
      attribution.py
      maturation.py     # per-sense clocks, E/I lateral dynamics, dials
      modulator.py      # three-factor gate M_t
      visual_map.py
      hearing.py        # sound map, sequence predictor, familiarity statistics
      retention.py      # fast and slow weights, replay buffer
      agent.py          # Stage0Agent: wires the modules together
    evaluator/          # may use Truth; never trains anything
      truth.py
      probes.py         # frozen-weight test batteries
      interventions.py
      metrics.py
scripts/stage0_run.py
scripts/stage0_ablation.py
scripts/stage0_report.py
scripts/stage0_ei_sweep.py
configs/stage0/default.yaml
configs/stage0/conditions.yaml
tests/baby/stage0/test_*.py
docs/results/stage0_*.md
```

### 0.5 One step, in order

```python
# run.py: all learners are created once, at the start, and never re-created.
agent = Stage0Agent(cfg, seeds)
obs, truth = world.reset()
for t in range(cfg.total_steps):
    state, age = agent.clock.tick(t)
    cmd = agent.act(state, age)              # motor generator; the efference copy stays inside the agent
    agent.cache_predictions(cmd)             # predictions are made BEFORE the outcome exists
    obs, truth = world.step(cmd)             # truth goes to the evaluator only
    agent.observe(obs)                       # maps, predictors, familiarity, attribution, in that order
    if cfg.replay and state == "quiet_rest":
        agent.replay_own_sequences()
    evaluator.log(t, agent.outputs(), truth) # logs only; never trains
    if evaluator.probe_due(t):
        with agent.frozen():                 # no learning during probes
            evaluator.run_probes(agent, world)
```

Inside `agent.observe`, the raw sensory vector goes to the body map **before** attribution runs. Attribution may attenuate a behavioural readout. It never attenuates what the maps learn from.

---

## S0. Scaffolding

**Goal:** the package exists. Config, flags, seeds, logs and the learner/evaluator boundary are in place before any learning code.

**Build:**

1. **`config.py`.** A frozen dataclass, loaded from YAML. Every flag in Appendix A is a field. Unknown keys are an error. A skeleton:
   ```python
   from dataclasses import dataclass, field

   @dataclass(frozen=True)
   class Stage0Config:
       total_steps: int = 50_000
       dt_ms: int = 20
       environment: str = "womb"          # womb | womb_rigid | bed | open
       self_contact: bool = True
       twitches: bool = True              # False = matched-budget continuous movement
       weak_early_muscle: bool = True
       body_map: bool = True
       homeostasis: bool = True
       three_factor: bool = True
       surprise_modulation: bool = False  # switched on only after S5 passes
       forward_model: bool = True
       efference_copy: bool = True
       efference_shuffle: bool = False
       temporal_memory: str = "delays"    # delays | reservoir
       attribution: bool = True
       lateral_dynamics: bool = True
       inhibition_maturation: bool = True
       gain_schedule: bool = True
       plasticity_schedule: bool = True
       waves: bool = True
       wave_structure: str = "real"       # real | noise | spatial_shuffle | temporal_shuffle
       wave_direction_bias: bool = False
       visual_plasticity: bool = True
       audition: bool = True
       prenatal_filter: str = "waveform"  # waveform | envelope | none
       heartbeat: bool = True
       caregiver_exposure: bool = True
       speech_source: str = "synthetic"   # synthetic | tts
       pairing_shuffle: bool = False
       replay: bool = False
       consolidation: bool = True
       params: dict = field(default_factory=dict)   # numeric parameters, from YAML
   ```
2. **`types.py`.** `Observation`, `MotorCommand`, `Truth` and `AgentOutputs`, as in Appendix C.
3. **`seeds.py`.** `SeedTree(root).child("world" | "motor" | "body_map" | ...)` returns a `numpy.random.Generator`. Children come from `np.random.SeedSequence(root)`, keyed by a stable hash of the name, so adding a module doesn't shift the other streams.
4. **`log.py`.** `RunLog` writes to `runs/<run_id>/`:
   - `config.yaml`;
   - `steps_<chunk>.npz` every 1,000 steps;
   - `events.jsonl` for state changes, interventions, probes and checkpoints;
   - `metrics.json`;
   - `ckpt_<step>.npz`.

   It records wall time per 1,000 steps.
5. **`scripts/stage0_run.py`.** Flags: `--config`, `--condition`, `--seed`, `--steps`, `--out`. Learners can be stubs for now.

**Tests:**
- **`test_boundary.py`.** It parses every module under `agent/` and `learner/` with `ast`, and fails if any of them:
  - imports `world`, `evaluator` or `truth`;
  - mentions `Truth`.

  `Stage0Agent.observe` accepts only an `Observation`.
- **`test_determinism.py`:** two 500-step runs with the same seed give identical `.npz` arrays and event logs.
- **`test_config.py`:** a YAML round trip works, `conditions.yaml` parses, and an unknown flag raises an error.

**Done when:**
- [ ] The three tests pass.
- [ ] `scripts/stage0_run.py --steps 2000` writes a complete run folder with stubbed learners.

---

## S1. Grid womb, body and senses

**Goal:** a cheap, closed-loop body that can be placed in four environments.

**Build:**

1. **Body (`world/body.py`).**
   - A planar body: head and torso joined rigidly, and four limbs with two joints each (shoulder and elbow, hip and knee). That makes 8 joints.
   - Joint angles are continuous, with limits and damped second-order dynamics, driven by torques in [−1, 1].
   - Positions are continuous in a 32 × 32 arena. Contacts are rasterised onto the grid only for display.
2. **Environments (`world/womb.py`).** Each has one parameter block in `default.yaml`.

   | Environment | Wall | Support |
   |---|---|---|
   | `womb` | soft elliptical wall | weak gravity (buoyancy-like), fluid damping |
   | `womb_rigid` | the same ellipse, rigid | the same |
   | `bed` | flat rigid floor, open above | full gravity |
   | `open` | none | weak gravity |

3. **Skin (`world/contacts.py`).**
   - 48 receptors along the segments, denser on the hands and face:
     - head: 10, including 2 per cheek;
     - torso: 6;
     - each arm: 9, densest at the tip;
     - each leg: 7.
   - Pressure ranges over [0, 1]. Against the soft wall it is graded by penetration depth; against a rigid surface it is 1 on contact.
   - When one segment touches another, receptors on both segments respond: a double touch. `self_contact=False` lets segments pass through each other.
   - The receptor order is permuted once per seed, so channel numbers carry no body-part information.
4. **Proprioception.** The 8 angles are normalised to [−1, 1] and the 8 velocities are clipped. Gaussian noise is added, and the signal arrives with a fixed 1-step delay.
5. **Truth.** For each receptor, `Truth` holds its body region (one of 6: head, torso, left arm, right arm, left leg, right leg) and the current contact source (none, wall, self or external).

**Tests:**
- **Physics sanity:**
  - no NaNs;
  - joint limits hold;
  - with zero torque, kinetic energy decays.
- **Self-contact:** a forced hand-to-face contact activates receptors on both segments.
- **Permutation:** receptor order differs between seeds, and `Truth` maps each permuted channel back to its region.
- **Environments differ:** under the same motor noise, `womb` gives more contact per 1,000 steps than `bed`.

**Done when:**
- [ ] The tests pass.
- [ ] Contact frequency and contact diversity (distinct receptor sets touched) are logged for every environment. They will be needed to explain womb vs. bed results later.
- [ ] Wall time per 1,000 steps is recorded.

---

## S2. Clock and motor generator

**Goal:** CHARITH has a developmental age and sleep and wake states, and it moves the way a fetus does: mostly sparse, weak twitches.

**Build:**

1. **Clock (`agent/clock.py`).**
   - **Age:** `age = t / total_steps`, from 0 to 1. Reports may map age to gestational weeks (for example 0 ↔ 24 weeks, 1 ↔ 40 weeks). That mapping is a declared convention, not a calibration.
   - **States:** active sleep, quiet rest and wake-like, with configurable shares and mean durations. Start with 60/25/15%. That is an assumption, not fetal sleep staging.
2. **Motor generator (`agent/motor.py`).**
   - **Active sleep:** sparse, weak impulses lasting 1–3 steps, usually on one joint, with refractory gaps and occasional coordinated bouts.
   - **Wake-like:** longer, smoother, multi-joint movements.
   - **Quiet rest:** near silence.
   - **Efference copy:** the command itself, available to the learner at the step it is issued.
   - **`weak_early_muscle`:** torque scale grows with age. In a Hebbian spinal model, the weak contractility of early fetal muscle helped learning (Enander et al. 2022).
   - **`twitches=False`:** continuous, low-amplitude random movement with the same total |torque| per state.

**Tests:**
- Twitch statistics: sparsity, duration and the fraction of single-joint impulses.
- The matched budget equals the twitch budget within 5%.
- The efference copy equals the executed command, step for step.
- State shares are within tolerance over 10,000 steps.

**Done when:**
- [ ] The tests pass.
- [ ] A 10,000-step run logs states, twitch rate and torque budget.

---

## S3. Body map

**Goal:** a sheet of units that comes to tune to single body parts, learning only from anonymous touch and position channels.

**Build (`learner/body_map.py`):**

1. **Input.** `x = [touch (48), proprio (16)]`. Each modality is normalised by its own running (causal) mean and variance, then scaled by a fixed per-modality factor so that 48 touch channels don't swamp 16 position channels.
2. **Sheet.** 64 units on an 8 × 8 grid, with small random initial weights.
3. **Update** (competitive Hebbian learning, in three-factor form):
   ```text
   b    = argmin_j ||x - w_j||^2 + lambda_usage * u_j        # usage homeostasis
   h_jb = exp(-d_sheet(j, b)^2 / (2 * radius(age)^2))       # replaced by settled activity in S6
   w_j += eta_map(age) * M_t * h_jb * (x - w_j)
   u_j  = (1 - beta) * u_j + beta * [j == b]
   M_t  = state_gain[state] * (1 + kappa * surprise_t)       # learner/modulator.py
   ```
   - `radius` and `eta_map` shrink with age. `eta_map` has a floor above zero: by default, 10% of its starting value. Learning never stops.
   - `state_gain` defaults to 1.0 in active sleep, 0.5 in wake-like and 0.2 in quiet rest.
   - `three_factor=False` sets `M_t = 1`.
   - `kappa = 0` until `surprise_modulation` is switched on, after S5.
4. **Probe (`evaluator/probes.py::body_map_probe`).** With learning frozen and the motor generator silent:
   - Touch each body region in turn: several receptors at a time, 10 repetitions each.
   - Record each unit's response `a_j = exp(-||x - w_j||^2 / sigma^2)`.
   - Compute selectivity and the single-part fraction (Appendix B).
   - The null distribution comes from 100 shuffles of the receptor-to-region labels, keeping the counts per region.

**Tests:**
- On a synthetic stream with known clusters, the map recovers the clusters.
- With homeostasis on, every unit wins at least 1% of steps over 10,000 synthetic steps.
- The learning-rate floor holds.
- `three_factor=False` gives `M_t = 1`.
- A probe leaves the weights bit-identical.

**Done when:**
- [ ] The tests pass.
- [ ] In `womb`, the single-part fraction beats the shuffled-label null in at least 4 of 5 seeds, and on the mean.

---

## S3.5 Integration checkpoint

Stop and run the body loop end to end before adding prediction.

1. Run the full suite.
2. Run 4 environments × 5 seeds × 50,000 steps. Adjust the step count after the runtime is measured.
3. Run three ablations in `womb`:
   - `twitches=False` (matched budget);
   - `pairing_shuffle=True`: the proprioceptive stream is delayed by a random offset, which breaks the touch–position contingency;
   - `weak_early_muscle=False`.
4. Write `docs/results/stage0_s35.md` with the selectivity and contact statistics.
   - The literature predicts that `womb` beats `bed` (Yamada et al. 2016) and that soft beats rigid (Kim et al. 2022). Report what actually happens.
   - If those predictions don't hold, analyse contact frequency and correlation structure before changing anything.
5. Commit with the numbers in the commit message.

---

## S4. Forward model and its action-blind twin

**Goal:** a predictor of CHARITH's own sensations that does better when it is given the motor command than when it isn't.

**Build (`learner/predictor.py`):**

1. **Target.** The normalised sensory vector `s` (64 dimensions) at horizons `d` of 1, 3 and 10 steps.
2. **Features.**
   - **`delays` (baseline):** `phi_t = [1, s_t … s_{t-5}, a_t … a_{t-5}]`.
   - **`reservoir`:** a fixed, sparse random recurrent network of 128 units with leak `alpha` and spectral radius below 1, driven by `[s_t, a_t]`. Then `phi_t = [1, s_t, z_t]`.
   - **The twin:** identical, minus every action input.
3. **Update.**
   - A delay queue holds `phi_t` until its target `s_{t+d}` has arrived. Nothing is ever fitted to an observation that didn't yet exist when the prediction was made.
   - The rule is normalised least mean squares with a Huber error:
     ```text
     W_d += eta_pred * huber_grad(e) * phi^T / (1 + ||phi||^2)
     ```
4. **Likelihoods.** Running per-modality residual variances, with floors, give Gaussian log-likelihoods. From them:
   ```text
   motor_evidence_t = log p(s_{t+1} | phi with actions) - log p(s_{t+1} | twin phi)
   surprise_t       = standardised residual of the action model
   ```
5. **`efference_shuffle=True`:** the action trace is shifted by a random lag. This is a control.

**Tests:**
- On a synthetic linear system with action effects, the action model beats the twin.
- `efference_shuffle=True` removes that advantage.
- **No future leakage:** the queue releases `phi_t` only when `s_{t+d}` exists.
- The reservoir's spectral radius is below 1.

**Done when:**
- [ ] The tests pass.
- [ ] In `womb` runs, the action model's error is below the twin's on self-generated contacts, in at least 4 of 5 seeds.

---

## S5. Attribution and the intervention harness

**Goal:** CHARITH reports each sensation as *self*, *external or unexplained*, or *uncertain*, without ever seeing a label. Its accuracy is checked with interventions it can't see labelled.

**Build:**

1. **Attribution (`learner/attribution.py`).** From motor evidence `E` and residual `R`:
   ```text
   p_self        = sig((E - tau_E) / s_E) * sig((tau_R - R) / s_R)
   p_unexplained = sig((R - tau_R) / s_R) * (1 - sig((E - tau_E) / s_E))
   p_uncertain   = 1 - p_self - p_unexplained          # clipped at 0
   ```
   - The thresholds are operational. They are fitted on calibration seeds by the evaluator, stored with the run, and never fed back into learning.
   - A large residual means *unexplained*, not automatically external.
2. **Interventions (`evaluator/interventions.py`).** Each one logs its truth label. The learner only feels the result.

   | Intervention | What happens |
   |---|---|
   | Passive limb displacement | An external torque moves a joint while the motor generator is held silent |
   | Delayed feedback | An extra k-step sensory delay for a window |
   | Omitted expected contact | A patch of wall is removed for a moment |
   | External touch | A probe presses chosen receptors |
   | External touch during own movement | A mixed event |

3. **Orienting readout** (a weak check only).
   - In the wake-like state: `orient = g * cheek_touch * (1 - attenuation * p_self)`.
   - The reflex parameters are the same for self and external touch.
   - Compare the responses to self cheek touch and external cheek touch.
   - Treat this as qualitative. Rooting results in babies are small and mixed (Rochat & Hespos 1997; Touraton et al. 2026).

**Tests:**
- Each intervention produces the right truth label.
- The attribution module never imports truth (S0 test).
- Mixed events are labelled as mixed.

**Done when** (held-out seeds):
- [ ] Motor evidence separates self-generated from externally imposed contacts better than chance, in at least 4 of 5 seeds. Report the AUC.
- [ ] `efference_copy=False` and `efference_shuffle=True` each bring that AUC near chance.
- [ ] Results for removing proprioception are reported.
- [ ] The orienting difference, if any, disappears with `efference_copy=False`. Otherwise it is an encoded rule, not learned discrimination.

---

## S6. Maturation

**Goal:** each sense moves from broad, prolonged bursts to specific, brief responses on its own schedule, and that change alters what the maps learn.

**Build (`learner/maturation.py`):**

1. **Clocks.** Each sense has its own maturation variable:
   ```text
   m_s = sigmoid((age - switch_s) / width_s)
   ```
   - Default order: hearing first, then touch, then vision last.
   - Preterm babies detect rhythm violations at 30–34 weeks (Edalati et al. 2022), while the shift for touch comes at 35–37 weeks (Fabrizi et al. 2011).
2. **Three dials per sense:**
   - inhibition (`g_I` and `tau_I`);
   - input gain;
   - learning rate, with its floor.

   Each has its own flag: `inhibition_maturation`, `gain_schedule` and `plasticity_schedule`.
3. **E/I lateral dynamics (`lateral_dynamics`).**
   - After the feedforward drive `d_j = exp(-||x - w_j||^2 / sigma^2)`, settle for `S` steps:
     ```text
     a <- F(gain(m) * d + K_exc * a - g_I(m) * i)
     i <- i + (dt / tau_I(m)) * (-i + K_inh * a)
     ```
   - `K_exc` is a narrow Gaussian on the sheet and `K_inh` a broad one. `F` is a rectifier with saturation.
   - The settled activity `a` replaces the fixed Gaussian `h` in the S3 update, so maturation changes what is learned, not just a readout.
4. **Find the regimes numerically first.**
   - `scripts/stage0_ei_sweep.py` sweeps `g_I` and `tau_I` on synthetic input. It classifies each setting as broad and prolonged (early) or localised and transient (late).
   - Pick the schedules from the sweep. These equations don't guarantee the switch.
   - For a stronger mechanistic comparison, the synaptic-kernel model of Romagnoni et al. (2020) can be added in S10 as an option.
5. **State gating.** In the wake-like state, only the behavioural readout of predicted self input is attenuated. The raw path into the maps is never attenuated. Twitch feedback isn't gated in sleep either (Tiriac & Blumberg 2016).

**Tests:**
- The dials are separable: changing one leaves the other two unchanged.
- The learning-rate floor holds.
- Attenuation doesn't change the raw map input.
- For the chosen parameters, the sweep classifies `m = 0` as early and `m = 1` as late.

**Done when:**
- [ ] With `inhibition_maturation=True`, burst probability falls and specificity rises with age. Report the curves.
- [ ] `inhibition_maturation=False` changes those curves.
- [ ] Changing only `plasticity_schedule` does not reproduce the change in specificity.
- [ ] With the twitch rate held constant, the burst component of the twitch-evoked response fades with age while the specific response stays. Measure the two separately: in preterm babies only the fast, movement-evoked component fades by term (Whitehead et al. 2018).

---

## S6.5 Integration checkpoint

1. Run the full suite.
2. Run the S1–S6 loop in `womb` and `bed`, 5 seeds each.
3. Run these ablations: `twitches`, `self_contact`, `efference_copy`, `three_factor`, `inhibition_maturation`, `lateral_dynamics`.
4. Turn on `surprise_modulation` and compare it with off. Keep it on only if it helps on held-out seeds.
5. Write `docs/results/stage0_s65.md` and commit with the numbers.

If anything regresses relative to S3.5, fix it here. Don't carry it into S7.

---

## S7. Internal waves and the visual map

**Goal:** before any light, internal waves tune a small visual map that is then ready for real input.

**Build:**

1. **Waves (`agent/spontaneous.py`).** A 16 × 16 excitable sheet with three states: rest, active and refractory.
   - Sparse random nucleation.
   - Local propagation: a cell activates when at least n of its neighbours are active.
   - Refractory recovery.
   - An optional forward-flow bias (`wave_direction_bias`, off by default).
2. **Visual map (`learner/visual_map.py`).**
   - 16–32 units, fed with sampled 5 × 5 patches.
   - Competitive normalised Hebbian learning:
     ```text
     w <- (w + eta * y * x) / ||w + eta * y * x||
     ```
   - Lateral competition between units.
   - It updates on every 5th step, for cost.
3. **Isolation.** Visual input reaches only the visual map: never the body map, never hearing. A test checks this.
4. **Controls (`wave_structure`):**
   - `noise`: matched energy, independent pixels;
   - `spatial_shuffle`;
   - `temporal_shuffle`;
   - `waves=False`;
   - `visual_plasticity=False` with the waves still on.
5. **Eye-opening probe (used in S9).** Simple synthetic scenes of moving bars and blobs. It measures how fast the visual map adapts, using the same weights.

**Tests:**
- Wave statistics: the refractory period holds, and wave sizes vary.
- Receptive fields become localised with waves but not with noise, in a short synthetic run.
- The isolation test passes.

**Done when:**
- [ ] Receptive-field localisation and orientation diversity beat the noise and shuffled controls in at least 4 of 5 seeds.
- [ ] Learning speed at eye opening is reported against `waves=False`. Networks pretrained on retinal waves have learned faster (May et al. 2025), but that is a simulation result, so report the result whichever way it goes.

---

## S8. Hearing

**Goal:** CHARITH hears the womb (a heartbeat, noise and its caregiver's muffled voice) and becomes familiar with that voice and that language's rhythm. The learner it uses is the one Stage A continues with.

### S8.1 Sound sources (`world/sound.py`)

- **Heartbeat:** quasi-periodic, low-frequency thumps whose rate drifts. Present unless `heartbeat=False`.
- **Internal noise floor.**
- **Caregiver speech,** in two modes:
  - **`synthetic`** (tests and early runs): a procedural speech-like signal.
    - It has a harmonic source with a pitch contour (falling over each phrase, with stress peaks), 2–3 moving formant resonances, and syllable envelopes.
    - Speakers differ in pitch, formant scaling and rate.
    - "Languages" differ in rhythm class: how regular the intervals are, and the share of vowels.
    - These are approximations, not real languages.
  - **`tts`** (live runs, S8.4): LLM caregiver text, converted to a waveform by a local TTS engine.
- **Womb filter (`prenatal_filter`):**
  - `waveform`: a low-pass filter. Start at the 500-Hz cutoff used in newborn voice-preference tests (Spence & Freeman 1996), and keep it configurable.
  - `envelope`: the amplitude envelope only. This is an ablation.
  - `none`: full band from the start.

  The filtered speech is mixed with the heartbeat and noise at randomised levels and phases. Speech is present for a configurable share of the time.
- **Truth:** speaker id, language id, utterance id and transcript.

### S8.2 Front end (`agent/frontends.py`)

- **Frames:** audio at 16 kHz, so each 20 ms world step is one 320-sample frame.
- **Filterbank:** fixed, with 24 log-spaced band-pass channels (scipy.signal) and log-energy compression.
- **Periodicity features:** 8 low-frequency features, from normalised autocorrelation at lags for 80–400 Hz, so voicing and pitch survive the low-pass filter.
- **Birth-ready channels:** the full-band channels exist from the start. Before birth they are only attenuated.

### S8.3 Learners (`learner/hearing.py`)

- **Sound map:** 48 prototypes, using the same competitive Hebbian rule and the same maturation coupling as the body map.
- **Sequence predictor:**
  - the same family as S4, with horizons of 1, 3 and 10 frames;
  - plus leaky traces with time constants from about 0.05 s to 2 s.

  This object is Stage A's sequence learner. It continues after birth and is never re-created.
- **Familiarity statistics:** running counts of prototype occupancy and transitions. They are kept separate from prediction error, because prediction error alone mixes up familiarity with how predictable a sound is anyway.

### S8.4 Live caregiver (two-stage acceptance)

- **`caregiver/womb_talk.py`:** an Ollama prompt for an expectant parent talking or reading aloud to the baby.
  - It gets no access to CHARITH's state, since there is no joint attention before birth.
  - The text goes to TTS and then into `world/sound.py`.
  - Audio is cached by utterance id. Transcripts go to `Truth` only.
- **TTS:** a local, offline engine with several voices and at least three languages, for example Piper. Check its current licence and availability first. The TTS engine is part of the world, not of the learner.
- **Run order:** the default Ollama model first, then the stronger local model.

### S8.5 Probes (frozen weights)

| Probe | Design |
|---|---|
| **Voice familiarity** | Held-out caregiver utterances vs. at least 3 unfamiliar voices, loudness-matched, with the same words where possible |
| **Language rhythm** | Native vs. a different rhythm class and vs. a similar one, across speakers. Newborns prefer their native language (Moon et al. 1993) |
| **Prenatal foreign language** | Exposure to native plus one foreign language; then native vs. exposed foreign vs. unexposed foreign (the René et al. 2025 design) |
| **Trained variants** | Pitch variants heard before birth vs. untrained ones (the Partanen et al. 2013 design) |
| **Oddball** | With a many-standards control and omissions |
| **Habituation** | With recovery, dishabituation and a sensor-adaptation control. Fetal habituation has been shown for tones (Muenssinger et al. 2013) but not for syllables (Hartkopf et al. 2016) |

**Tests:**
- No transcript or id reaches the learner.
- Each filter mode has the right spectrum.
- The periodicity features survive the 500-Hz low-pass, and `envelope` mode removes them.

**Done when:**
- [ ] Caregiver familiarity beats the unfamiliar voices on held-out utterances, in at least 4 of 5 seeds.
- [ ] Native rhythm beats the foreign rhythm.
- [ ] `prenatal_filter="envelope"` lowers voice familiarity, as Spence & Freeman's result predicts.
- [ ] The `none` result is reported with no direction claimed. In self-supervised speech models, simulated prenatal exposure didn't improve the match to infant data (Cruz Blandón et al. 2025).
- [ ] Live runs with both Ollama models are complete and logged.

---

## S9. Retention and the birth transition

**Goal:** birth changes the world, not the brain. The prenatal skills are still there afterwards, on the same weights.

**Build:**

1. **Retention (`learner/retention.py`)**, for every learner:
   ```text
   W_fast += online_update - lambda_anchor * (W_fast - W_slow)
   W_slow += epsilon * (W_fast - W_slow)
   ```
   - Optional replay of CHARITH's own short sequences during quiet rest, from a buffer of 2,048 segments, keeping their time order.
   - Replay presentations are counted separately from real experience.
2. **Birth (`world/birth.py`).** Over a transition window:
   - the filter cutoff rises to full band;
   - vision switches from waves to synthetic scenes;
   - support and gravity become bed-like.

   The learners carry on unchanged.
3. **Checkpoints** of the complete state, before and after birth:
   - weights;
   - recurrent states;
   - normalisers, buffers and statistics;
   - age;
   - every RNG state.

**Tests:**
- Save, then load, then run a matched trace: the predictions are identical.
- No learner is re-created at birth: object ids and update counters continue.
- Replay counts are kept separate from real exposure.

**Done when:**
- [ ] Post-birth retention curves are reported on the same weights, for body-map selectivity, attribution AUC and familiarity.
- [ ] Results are reported for replay off vs. on, and for `consolidation=False`. Sleep-like replay has reduced forgetting in artificial networks (Tadros et al. 2022), but that doesn't show how fetal consolidation works.

---

## S10. Acceptance

- **Conditions** go in `configs/stage0/conditions.yaml`: FULL, plus one condition per row of Appendix A.
- **Seeds:** at least 5 per condition, with calibration seeds kept separate.
- **Scripts:** `scripts/stage0_ablation.py` writes one JSON line per run, and `scripts/stage0_report.py` writes `docs/results/stage0_acceptance.md`.

**Done when:**
- [ ] Every flag in Appendix A changes at least one metric when turned off.
- [ ] FULL meets each section's bar on held-out seeds.
- [ ] Live caregiver runs are done with both models.
- [ ] A runtime table is included.
- [ ] Every failure is reported with its contact, spectral or regime statistics, not tuned away.

---

## S11. Specified, not built: MIMo v2 as the second world

- **Body:** use MIMo v2's newborn configuration (MIT licence) as the body, with a soft enclosure or compliant contacts and rendering off. MIMo has no hearing, so add the womb sound from `world/sound.py`.
- **Interface:** keep a stable receptor interface: normalised joint coordinates and fixed skin patches mapped to physical sites, with fixed order, units and delays. New channels are added by a declared expansion rule.
- **Weight transfer:** if grid joints have no defensible match to MIMo joints, don't force weight transfer. Run the same algorithm in a separate embodiment and say so.
- **Migration test:** compare predictions on a matched trace before and after the move. Measure runtime, since MIMo's contact simulation can be CPU-bound.

---

## Appendix A. Flags and what turning each off should break

| Flag (off value) | Removes | Should change |
|---|---|---|
| `environment=bed` / `open` | the womb's enclosure | body-map selectivity; contact statistics |
| `environment=womb_rigid` | the soft wall | contact diversity; selectivity |
| `self_contact=False` | double touch | selectivity near the hands and face; self attribution |
| `twitches=False` | sparse twitches (matched budget) | selectivity |
| `weak_early_muscle=False` | weak early torque | selectivity |
| `pairing_shuffle=True` | touch–position contingency | selectivity |
| `homeostasis=False` | the usage penalty | dead units; map coverage |
| `three_factor=False` | the state gate (`M_t = 1`) | learning in wake vs. sleep; selectivity |
| `surprise_modulation=True` | adds the surprise gate | kept only if it helps on held-out seeds |
| `efference_copy=False` | the motor input to the predictor | motor evidence; attribution AUC; orienting |
| `efference_shuffle=True` | the command's timing | attribution AUC |
| `temporal_memory=reservoir` | swaps in the reservoir | prediction error (comparison, not ablation) |
| `lateral_dynamics=False` | E/I settling (fixed Gaussian `h`) | burst and specificity curves |
| `inhibition_maturation=False` | the inhibition schedule | burst probability; specificity |
| `gain_schedule=False` | the gain schedule | early burst probability |
| `plasticity_schedule=False` | learning-rate decay (constant rate) | stability; retention |
| `waves=False` | internal waves | receptive fields; eye-opening speed |
| `wave_structure=noise` / `spatial_shuffle` / `temporal_shuffle` | wave structure | receptive-field localisation |
| `visual_plasticity=False` | visual learning | receptive fields (control) |
| `prenatal_filter=envelope` | voicing and pitch | voice familiarity |
| `prenatal_filter=none` | the womb filter | reported, no direction claimed |
| `heartbeat=False` | the heartbeat | familiarity baselines |
| `caregiver_exposure=False` | the caregiver's voice | voice and rhythm familiarity |
| `replay=True` | adds replay | retention (comparison) |
| `consolidation=False` | the slow anchor | retention |

The module switches (`body_map`, `forward_model`, `attribution`, `audition`) turn a whole module off. They aren't ablations: log which metrics become undefined instead.

## Appendix B. Metric definitions

| Metric | Definition |
|---|---|
| **Selectivity of unit j** | `SI_j = (r_max - r_rest) / (r_max + r_rest)`. `r_max` is the mean response to the best body region; `r_rest` is the mean response to the others |
| **Single-part fraction** | The share of units with `SI_j > 0.5` (a declared threshold), compared with the shuffled-label null |
| **Motor-evidence AUC** | The ROC AUC of motor evidence for self-generated vs. externally imposed contact events |
| **Calibration** | The expected calibration error of `p_self` on held-out seeds |
| **Burst probability** | The share of probe stimuli that activate more than 50% of a map's units |
| **Specificity** | The share of total map activity that falls in the stimulated region's preferred units |
| **Latency** | The number of settling steps to peak activity |
| **Twitch-evoked burst fade** | The burst-probability component of the response to isolated twitches, tracked by age with the twitch rate held constant, separately from the specific response |
| **Receptive-field localisation** | The share of weight energy within 3 × 3 of the peak |
| **Orientation diversity** | The circular spread of the receptive fields' fitted orientations |
| **Eye-opening speed** | Steps until the map reaches 90% of its asymptotic reconstruction on new scenes |
| **Familiarity** | Two scores: (1) mean log-likelihood under the hearing predictor; (2) the occupancy- and transition-based score. Each effect is the difference between familiar and unfamiliar items, paired and held out |
| **Retention** | The change in each metric between the birth checkpoint and later times, on the same probes |

**Pass rule** unless a section says otherwise: the result beats its control in at least 4 of 5 held-out seeds, and on the mean.

## Appendix C. Interfaces

```python
@dataclass(frozen=True)
class Observation:
    t: int
    touch: np.ndarray      # (48,) float32 in [0, 1]; receptor order permuted per seed
    proprio: np.ndarray    # (16,) float32: 8 angles + 8 velocities, noisy, 1-step delay
    audio: np.ndarray      # (320,) float32: this step's waveform after the womb filter
    visual: np.ndarray     # (16, 16) float32: waves before birth, scenes after

@dataclass(frozen=True)
class MotorCommand:
    torque: np.ndarray     # (8,) float32 in [-1, 1]

@dataclass(frozen=True)
class Truth:               # world/ and evaluator/ only
    receptor_region: np.ndarray   # (48,) int, 0-5
    contact_source: np.ndarray    # (48,) int: 0 none, 1 wall, 2 self, 3 external
    intervention: str | None
    audio_meta: dict              # speaker, language, utterance id, transcript

@dataclass(frozen=True)
class AgentOutputs:
    p_self: float
    p_unexplained: float
    p_uncertain: float
    motor_evidence: float
    body_map_activity: np.ndarray
    sound_map_activity: np.ndarray
    familiarity: dict
    orient: float

class World:
    def reset(self) -> tuple[Observation, Truth]: ...
    def step(self, cmd: MotorCommand) -> tuple[Observation, Truth]: ...
    def apply_intervention(self, spec) -> None: ...   # evaluator only

class Stage0Agent:
    def act(self, state: str, age: float) -> MotorCommand: ...
    def cache_predictions(self, cmd: MotorCommand) -> None: ...
    def observe(self, obs: Observation) -> None: ...
    def outputs(self) -> AgentOutputs: ...
    def frozen(self): ...                  # context manager: no learning
    def save(self, path) -> None: ...
    @classmethod
    def load(cls, path) -> "Stage0Agent": ...
```

## Appendix D. Known limits

- **Simulated time is short.** 50,000 steps of 20 ms is about 17 minutes, not months. Stage 0 can test mechanisms and ablations, not realistic amounts of exposure.
- **The forward model will be immature at birth by design.** In rats, the cerebellar internal model appears only by postnatal day 20 (Dooley et al. 2021). It keeps learning after birth.
- **Preference isn't measured.** Familiarity isn't preference. A behavioural preference test, in which CHARITH's own action chooses what it hears (as in DeCasper & Fifer 1980), needs a motivation system. That belongs to a later stage.
- **Synthetic "languages" are rhythm classes, not languages.** Claims about real languages need the `tts` runs.
- **Link to the causal core:** in Stage C, the forward model should be exposed through the causal core's simulator interface, so that the first verbs (effect atoms) build on what CHARITH learned about its own actions.
- **References:** every citation above is listed with links in `claude/stage0-womb-model-for-charith.md`.
