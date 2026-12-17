# CHARITH digital baby: Stage 0, the womb

> **17 Dec 2026: the "blank at birth" nursery path is closed.** See [docs/PATHWAY_CLOSED_blank_at_birth.md](docs/PATHWAY_CLOSED_blank_at_birth.md).

A simulated fetus in a womb. It has a flat body with four two-joint limbs, 48 touch receptors and 16
proprioceptive channels, and it moves on its own: twitches in active sleep and slower general
movements. The womb around it tightens with age and moves with breathing, the mother's walking and
her sleep on her side at night. The fetus learns from this online:

* **body maps** learn which receptors belong together;
* a **forward model** predicts what the fetus's own movements will make it feel, compared against
  an action-blind twin;
* **attribution** judges whether a touch was self-made or external.

Stage 0 asks whether womb experience alone lays down a body map and a sense of self-made touch
before birth. Each hypothesis is tested against controls, never tuned until it passes.

* The build follows [`doc/CHARITH_STAGE0_GUIDE.md`](doc/CHARITH_STAGE0_GUIDE.md).
* [`docs/results/stage0_changelog.md`](docs/results/stage0_changelog.md) is the record of every
  change made after seeing a result, and of every target and analysis rule declared before the runs
  that check it.

**Status (2026-12-09).** Revision 2, a more realistic womb, is built and tested (change log
entries 33–46). Its step-4 calibration runs were re-run in a clean venv and analysed (entry 47,
[`stage0_r2_step4.md`](docs/results/stage0_r2_step4.md)); T7 was then fixed with a slow receptor
baseline (entries 48–49), L was frozen at 100, and the T1, T3, T4 misses proved to be sampling
noise on three more seeds (entries 50–51).

**Milestone 1, the nursery (2026-12-16).** A small world, a caregiver loop (local Ollama LLM,
scripted or replayed) and full logs of what CHARITH and the caregiver attend to and say. See
[`docs/nursery.md`](docs/nursery.md).

**Stage A (2026-12-16).** A sequence learner that finds word boundaries in the nursery's letter
stream from statistics alone (no word list, no embeddings). See [`docs/stageA.md`](docs/stageA.md).

**Stage B, first version (2026-12-17).** First words bound to shapes only through the attention
gate (dominance, joint attention, contingency), judged from CHARITH's own percepts. See
[`docs/stageB.md`](docs/stageB.md).

[Play with CHARITH in the 3D nursery](docs/face3d.md) with `python scripts/face_run.py`.

---

## How the code fits together

### 1. The whole system

The learner side never sees the answers. Purple units receive only observations; green units may
read `Truth`, the ground truth of what physically happened.

```mermaid
flowchart TD
    CFG["Config files<br/>default.yaml, conditions.yaml"] --> ABL["stage0_ablation.py<br/>snapshots every config, runs the grid"]
    ABL --> RUN["run_stage0 (run.py)<br/>builds the units once, runs the loop"]
    SEED["SeedTree, ExposurePlan<br/>random streams, experience segments"] --> RUN
    RUN --> LOOP
    subgraph LOOP["Step loop, every 20 ms"]
        AGENT["Stage0Agent<br/>obs in; command, outputs out"]
        WORLD["World<br/>command in; obs, truth out"]
        EVAL["Evaluator<br/>reads truth and outputs, never trains"]
        AGENT -- "MotorCommand" --> WORLD
        WORLD -- "Observation" --> AGENT
        AGENT -- "AgentOutputs" --> EVAL
        WORLD -- "Truth" --> EVAL
    end
    EVAL --> LOG["RunLog (log.py)<br/>step records, events, metrics"]
    classDef agent fill:#EEEDFE,stroke:#534AB7,color:#26215C
    classDef truth fill:#E1F5EE,stroke:#0F6E56,color:#04342C
    class AGENT agent
    class WORLD,EVAL truth
```

`run_stage0` creates the world, the agent and the evaluator once and never re-creates them:

1. `World.reset()` gives the first observation.
2. The agent is built with the world's `ReflexWiring`, which is innate anatomy, not Truth.
3. On the exposure ladder, `begin_segment(age, hour)` is called on world, agent and evaluator before
   each experience segment.
4. After the last segment of each gestational week, the probes run inside `agent.frozen()`, so
   nothing learns during a test.

### 2. One step of the loop

The order matters: the forward model makes its predictions before the world produces the outcome.

```mermaid
sequenceDiagram
    participant A as Stage0Agent
    participant W as World
    participant E as Evaluator
    A->>A: clock.tick(t) gives the sleep state and age
    A->>A: act(state, age): the motor generator makes the command
    A->>A: cache_predictions(cmd): the forward model predicts first
    A->>W: world.step(cmd)
    W-->>A: Observation (touch 48, proprio 16)
    W-->>E: Truth (physical contact, body state)
    A->>A: observe(obs): normalise, body maps, forward model, attribution
    A-->>E: AgentOutputs
    E->>E: log(t, outputs, truth): statistics and step records
    Note over A,E: then t + 1, back to clock.tick
```

### 3. Inside `world.step`

`World` is a facade over three physics modules. On the exposure ladder it first advances the slow
womb processes. Then it runs the physics substeps and reads the skin. Finally `_emit` splits the
result two ways: what the receptors send becomes the agent's `Observation`, and the physical facts
become `Truth`.

```mermaid
flowchart TD
    CMD["MotorCommand<br/>8 joint torques"] --> RHY["Womb rhythms<br/>space, breathing, walking, night side shift"]
    RHY --> PHYS["Physics substeps<br/>limbs (body.py), wall (womb.py), self-contact"]
    PHYS --> SKIN["Skin pressures<br/>contacts.py: 48 receptors"]
    PHYS --> PROP["Proprioception<br/>joint angles and velocities, delay, noise"]
    SKIN --> EMIT["_emit (world.py)<br/>threshold, receptor adaptation, timing-shuffle delays"]
    PROP --> EMIT
    EMIT --> OBS["Observation<br/>to the agent: touch, proprio"]
    EMIT --> TRUTH["Truth<br/>to the evaluator only: contact, body state"]
    classDef truth fill:#E1F5EE,stroke:#0F6E56,color:#04342C
    classDef io fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
    class RHY,PHYS,SKIN,PROP,EMIT,TRUTH truth
    class CMD,OBS io
```

`_emit` is where "what happened" and "what was felt" separate. Physical pressure above the 0.05
threshold becomes contact in `Truth`. With receptor adaptation on, the agent receives
`|p − ã| + 0.15·min(p, ã)`, where ã is a slow running average of the pressure p. So a back resting on
the wall at 0.5 is felt as 0.075, while onsets and releases are felt strongly. The control
conditions also act here: `touch_timing_shuffle` delays only what the agent receives and leaves
`Truth` unchanged.

### 4. Inside `agent.observe`

The agent normalises the observation, then sends it down two paths: the body maps (what touches
where) and the forward model (what the agent's own movement will make it feel next). The forward
model's surprise gates how strongly the maps learn on the next step. Attribution comes last and only
shapes a behavioural readout; it never feeds the maps.

```mermaid
flowchart TD
    OBS["Observation<br/>touch 48, proprio 16"] --> BS["BodySense<br/>running normalisation to z, 64 values"]
    OBS --> TP["Touch pathway<br/>max(receptor output, skin wave)"]
    BS --> FM["ForwardModel<br/>efference copy + z, predictions and errors<br/>action model vs action-blind twin"]
    BS -- "proprio part of z" --> BM
    TP --> BM["Body maps<br/>touch map, position map"]
    FM -- "surprise gates learning" --> BM
    FM --> AT["Attribution<br/>p_self, p_external, orienting readout"]
    AT --> OUT["AgentOutputs<br/>to the evaluator"]
    BM --> OUT
    classDef agent fill:#EEEDFE,stroke:#534AB7,color:#26215C
    classDef io fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
    class BS,TP,FM,BM,AT agent
    class OBS,OUT io
```

---

## Every module: what it takes in, gives out and does

All paths below are under `src/charith/baby/stage0/` unless they start with `configs/` or `scripts/`.

### Launch and plumbing

| Unit | Takes in | Gives out | Job |
|---|---|---|---|
| `configs/stage0/default.yaml` | — | every parameter and flag | the FULL model's settings |
| `configs/stage0/conditions.yaml` | — | named overrides, seed sets, groups | ablations such as `waves_only`; calibration seeds 101–103, held-out seeds |
| `config.py` | YAML and overrides | frozen `Stage0Config` and its digest | one unchangeable config per run |
| `scripts/stage0_ablation.py` | conditions × seeds | `grid.json`, `results.jsonl` | saves every config at launch, runs them in parallel |
| `scripts/stage0_run.py` | one condition and seed | one run folder | a single simulation |
| `provenance.py` | git, the interpreter | commit, dirty flag, interpreter, package versions and locations | records where each run's code and numerics came from |
| `seeds.py` | one integer seed | named random streams | all randomness, reproducible |
| `exposure.py` | config, maternal phase | `ExposurePlan` of segments | the R0, R1 and R2 ladders: age, hour of day, probe points |
| `run.py` | config, seed | run folder, metrics | builds the three units, runs the loop |
| `log.py` | step records, events | `steps_*.npz`, `events.jsonl`, `metrics.json` | everything a run writes to disk |
| `types.py` | — | `Observation`, `MotorCommand`, `Truth`, `AgentOutputs`, `ReflexWiring` | the data types passed between units |
| `state.py` | nested state | flat arrays | checkpoints |

### World (may read Truth)

| Unit | Takes in | Gives out | Job |
|---|---|---|---|
| `world/world.py` `World` | `MotorCommand` | `Observation`, `Truth` | front door: womb rhythms, receptors, adaptation, timing-shuffle delays, interventions, segment jumps |
| `world/body.py` `Body` | torques, contact forces | joint angles, velocities, geometry | flat body: head, torso, four two-joint limbs |
| `world/womb.py` `Environment` | gestational week, wall drift | wall depth and pressure | a womb wall that tightens with age (also bed, open and rigid womb) |
| `world/contacts.py` `Skin` | limb geometry | 48 receptor pressures | wall contact and self-contact on the skin |
| `world/scenes.py` | — | visual frames | for after birth; not used in the womb |

### Agent, body side (observations only)

| Unit | Takes in | Gives out | Job |
|---|---|---|---|
| `agent/clock.py` `WombClock` | step t | sleep state, age, hour | active sleep, quiet and wake-like schedule |
| `agent/motor.py` `WombMotor` | state, age, hour | 8 torques, also kept as the efference copy | twitches, bouts, general movements |
| `agent/spontaneous.py` `SkinWaves` | rate | a wave pattern over the 48 channels | spontaneous skin waves for the touch map |
| `agent/frontends.py` `BodySense` | raw touch, proprio | normalised z (64 values) | running normalisation |

### Learners (observations only)

| Unit | Takes in | Gives out | Job |
|---|---|---|---|
| `learner/agent.py` `Stage0Agent` | `Observation` | `MotorCommand`, `AgentOutputs` | connects the parts; `frozen()` for probes |
| `learner/body_map.py` | z, learning gain | winning unit, updated weights | competitive Hebbian body map (S3) |
| `learner/predictor.py` `ForwardModel` | z, efference copy | predictions 1, 3 and 10 steps ahead; errors | action model vs action-blind twin (S4) |
| `learner/attribution.py` | motor evidence, residual | p_self, p_unexplained, p_uncertain; orienting | self vs external touch (S5) |
| `learner/modulator.py` | state, surprise | gain M | three-factor learning gate |
| `learner/maturation.py` | age | plasticity, gain, inhibition | developmental dials |
| `learner/visual_map.py` | retinal patches | — | visual pathway (S7, parked) |

### Evaluator (may read Truth, never trains)

| Unit | Takes in | Gives out | Job |
|---|---|---|---|
| `evaluator/evaluator.py` `Evaluator` | `AgentOutputs`, `Truth` | step records, metrics | collects statistics and runs the probes |
| `evaluator/truth.py` `ContactStats` | `Truth` | duty cycle, episodes, correlation structure | contact statistics, physical and as the receptors report them |
| `evaluator/schedule.py` | outputs, truth | state shares, movement, breathing, walking, space | the womb-schedule targets T1–T7 |
| `evaluator/anticipation.py` | predictions, hand–face contacts | anticipation index, latencies | benchmark after Reissland et al. 2014 |
| `evaluator/probes.py` | frozen agent, world | body-map selectivity against a shuffled-label baseline; twitch and maturation probes | weekly tests |
| `evaluator/interventions.py` | agent, world | session records | scripted touches for the attribution test |
| `evaluator/metrics.py` | arrays | numbers | pure metric functions |

---

## Rules that hold everywhere

* **The learner never sees the answers.** `Truth` goes only to the evaluator.
  [`tests/baby/stage0/test_boundary.py`](tests/baby/stage0/test_boundary.py) parses every file in
  `agent/` and `learner/` and fails if one imports `world`, `evaluator` or `truth`, or mentions
  `Truth` at all.
* **One seed tree.** All randomness comes from `SeedTree(seed)`, split into named streams. Switching
  a learner off therefore leaves the body's movement unchanged. Runs reproduce byte for byte, and
  [`scripts/stage0_verify_reference.py`](scripts/stage0_verify_reference.py) checks that against
  reference runs.
* **Information flows one way into the evaluator.** The evaluator never writes back to the agent.
  Probes run only inside `agent.frozen()`, and the scripted interventions act on the world only
  after the main loop ends, so a measurement cannot change what it measures.
* **Mechanisms are flags; ablations are named conditions.** Each mechanism can be switched in the
  config, and [`configs/stage0/conditions.yaml`](configs/stage0/conditions.yaml) names the
  conditions and condition groups.
* **Declared before run.** Targets, thresholds and analysis rules are written in the change log
  before the runs that check them. Parameters are fitted on calibration seeds 101–103 only and
  judged on held-out seeds.
* **Provenance.** Every grid saves each run's full config at launch, with the git commit and dirty
  flag. Every run records the interpreter, whether it is the project's `.venv`, and where numpy,
  scipy and PyYAML were loaded from.

---

## Running it

Python 3.11. Pin numpy 1.26: end-of-run values differ at float64 rounding between numpy 1.26 and
2.x.

```
python -m venv .venv
.venv\Scripts\python -m pip install numpy==1.26.4 scipy==1.16.3 pyyaml pytest
```

On macOS or Linux, use `.venv/bin/python` instead of `.venv\Scripts\python` in these commands.

Run the tests:

```
.venv\Scripts\python -m pytest -q tests/baby
```

Run one simulation (the default is the realistic womb on rung R0: 50,000 steps, 16 minutes of
simulated experience, a minute or two of compute):

```
.venv\Scripts\python scripts/stage0_run.py --seed 7 --out runs/demo
```

Run a grid of conditions × seeds in parallel. Grids refuse to start from uncommitted changes unless
you pass `--allow-dirty`.

```
.venv\Scripts\python scripts/stage0_ablation.py --group r2 --seeds calibration --rung R0 --out runs/r2_demo
```

A run folder holds `config.yaml` (the full config with provenance), `events.jsonl`, the per-step
records `steps_*.npz`, `metrics.json` and `timing.json`. Depending on the run it may also hold
`final_maps.npz`, `session.npz` and `contact_episodes.npz`. Run outputs are not tracked in git.

## Repository layout

```
configs/stage0/        default.yaml, conditions.yaml, frozen calibration files
doc/                   CHARITH_STAGE0_GUIDE.md, the build guide
docs/results/          the change log and result reports
scripts/               run, grid, analysis and verification scripts
src/charith/baby/stage0/
    agent/             clock, motor generator, spontaneous waves, normalisation
    learner/           Stage0Agent, body maps, forward model, attribution, maturation
    world/             World, body, womb environment, skin contacts
    evaluator/         Evaluator, contact and schedule statistics, probes, anticipation
tests/baby/stage0/     unit tests, boundary test, determinism and provenance tests
```
