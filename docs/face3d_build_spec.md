# Build spec: CHARITH's interactive 3D face (for a coding agent)

Written 2026-12-17 against `main` at `8d34bb9` of github.com/CharithL/DIGITAL_BABY_CHARITH.
Read this whole file before writing code. Read `docs/nursery.md` and `docs/stageB.md` too.

## 1. Goal

Show CHARITH, the digital baby, as a 3D infant face in a web browser, and let Charith talk to
it and play with it **in the caregiver's role**. The face is a *window onto CHARITH's real
state*: every movement of the eyes, hands and mouth comes from what the nursery simulation and
CHARITH's learners actually did on that turn. Nothing in the face is invented.

The person runs one command on their Windows PC, opens `http://localhost:8765`, and sees:

* a ~9-month-old baby's head and shoulders, seated behind a small play mat with the nursery toys;
* the baby's eyes following whatever CHARITH attends to (a toy, or the person, with eye contact);
* hands reaching, grasping, shaking and dropping toys when CHARITH does those actions;
* the mouth moving when CHARITH babbles, with an optional synthesized babble sound;
* a side panel with what CHARITH heard (as a letter stream, no spaces), the words it has grounded
  so far, and a flash when a word-thing pair passes the Stage B attention gate.

The person can type (or speak, through the browser's speech recognition) what the caregiver
says, click a toy to look at it, and press buttons for the caregiver's hand actions.

## 2. Project rules the build must respect (non-negotiable)

1. **The LLM is the parent, never the brain.** No LLM may decide anything the baby does or
   shows. The face reads CHARITH's state; it never generates it. Do not add any "make the face
   expressive" LLM call, sentiment model or canned emotion script.
2. **No built-in language in CHARITH.** The face must not show CHARITH saying real words unless a
   future learner produces them. Today CHARITH only babbles syllables (`infant.syllables` in
   `configs/nursery/default.yaml`); the mouth shows exactly those.
3. **Keep the 3D layer separate from the learning code.** All new code lives in a new package
   `src/charith/baby/face/`, a new script `scripts/face_run.py`, a new config
   `configs/face/default.yaml`, static files under `src/charith/baby/face/static/`, and tests in
   `tests/baby/face/`. Nothing under `nursery/` or `language/` may import from `face/`.
4. **Every component earns its place.** The face is opt-in (only `scripts/face_run.py` starts it).
   The one change allowed to existing code is an optional observer hook (section 4.1), and a test
   must prove it changes nothing when present.
5. **No new Python dependencies.** Use the standard library only for the server (`http.server`,
   `threading`, `queue`, `json`). numpy and pyyaml are already dependencies. The browser loads
   three.js from a CDN pinned to one version (see 6.1).
6. Do not touch `runs/`, Stage 0 code, or the Stage A/B experiment scripts. Charith's PC is
   running nursery experiments with Ollama: the face's default mode must not call Ollama.

## 3. What exists today (read these files)

| File | What matters for the face |
|---|---|
| `src/charith/baby/nursery/session.py` | `run_session(cfg, seed, out_dir, learners, caregiver)` runs the whole turn loop and builds one record `rec` per turn (see 3.1). |
| `src/charith/baby/nursery/infant.py` | `Infant.step` picks gaze by softmax over salience, maybe an action (`reach`, `drop`, `push`, `shake`), maybe a babble. `FACE = "face"` means CHARITH looks at the caregiver's face. |
| `src/charith/baby/nursery/caregiver.py` | `CaregiverView` (what the caregiver sees each turn) and `CaregiverTurn(attending_to, utterance, action, backend, ...)`. Backends: scripted, ollama, replay. |
| `src/charith/baby/nursery/world.py` | The 7x5 grid room. `CAREGIVER_ACTIONS = ("none","show","point","give","put_in","put_on")`. `apply_caregiver` validates actions and returns an error string when invalid. `snapshot()` gives each object's place, container, held and visible state. |
| `src/charith/baby/language/words.py` | `InfantMind(seq, words)` is the Stage A + Stage B learner, attached via `learners=[mind]`. `mind.words.n_events` counts gated bindings; `mind.words.grounded(kind)` lists grounded words with a feature *code*; `mind.words.gate_log` counts gate outcomes. |
| `src/charith/baby/language/stageb.py` | `run_stageB` shows how to build a mind (`SequenceLearner(stageA_config())`, `WordLearner(stageB_config(), seq)`) and how to decode codes to names with a `Nursery` built from the same `code_seed` (`decode_grounded`). |
| `configs/nursery/default.yaml` | Toys: ball (red sphere), cup (blue cylinder, container), duck (yellow), two green cube blocks (`block1`, `block2`), a big brown box (container, not movable). Seat at (3,4), reach radius 1.5. |

### 3.1 The per-turn record (already built in `run_session`)

```
rec = {
  "t": int,
  "infant": {"gaze": "<object id>" | "face", "gaze_slot": int|None,
             "attention_top": [[target, p], ...],   # top 3, target is object id or "face"
             "dominance": float, "action": "none|reach|drop|push|shake",
             "action_target": object id|None, "vocalisation": str|None,
             "heard": str, "n_visible": int},
  "caregiver": {"attending_to", "utterance", "action", "backend", "latency_s", "error", ...},
  "caregiver_action_applied": dict|None, "caregiver_action_error": str|None,
  "events": {"infant": [...], "caregiver": [...]},   # effect atoms: GRASP, RELEASE, CONTAIN, ...
  "measures": {"joint_attention", "follow_in_label", "responsive", "contingent", "gate_candidate"},
  "world": [{"id","place":[x,y],"inside","on","held","visible"}, ...],
}
```

This record is all the face needs, plus learner readouts (section 4.3).

## 4. Backend design

### 4.1 The one change to existing code: an observer hook

In `run_session` add a keyword argument `on_step: Callable[[dict], None] | None = None` and a
keyword argument `stop: threading.Event | None = None`.

* Right after `records.append(rec)` (and the file write), call `on_step(rec)` if given.
* At the top of each turn, `break` if `stop is not None and stop.is_set()`.
* Nothing else changes. Default behaviour and outputs must be byte-identical.

Test (`tests/baby/face/test_observer_hook.py`): run the same config and seed twice, once with
`on_step=None` and once with a callback that collects records; assert the two `steps.jsonl` files
and the two summaries are equal, and that the callback received one record per turn.

Do not copy or rewrite the turn loop anywhere else. The face reuses `run_session` as is.

### 4.2 A human caregiver backend (lives in `face/`, not in `nursery/`)

`src/charith/baby/face/human.py`:

```python
class HumanCaregiver:
    name = "human"
    def __init__(self, turn_seconds: float, inbox: queue.Queue): ...
    def turn(self, v: CaregiverView) -> CaregiverTurn: ...
```

Behaviour:

* The nursery runs in real time at a fixed tick (`turn_seconds`, default 1.0). `turn()` waits until
  the tick ends, collecting everything the person sent during the tick from `inbox`.
* Messages from the browser (all optional within a tick):
  * `{"kind": "say", "text": "look, the ball!"}` — the caregiver's utterance. If several arrive in
    one tick, join them with a space. Apply the same clean-up the Ollama backend uses: reuse
    `check_utterance(utt, max_words)` from `caregiver.py` and, if it rejects the text, still send
    it but trim it to `max_words` words (the person is the parent; don't silently drop them).
  * `{"kind": "look", "target": "<object id>" | "baby"}` — what the caregiver is attending to.
    This is *sticky*: it stays until the person looks elsewhere. Start as `"baby"`.
  * `{"kind": "act", "type": "show|point|give|put_in|put_on", "object": id, "target": id|None}` —
    one hand action. Only the last action in a tick is used. Invalid actions are fine: the world
    returns an error, the record logs it as `caregiver_action_error`, and the UI shows it.
* Return `CaregiverTurn(attending_to=<sticky look>, utterance=<joined text or None>,
  action=<last action or None>, backend="human", latency_s=<time waited>)`.
* Pausing: while paused (`{"kind": "pause", "on": true}`), `turn()` blocks until unpaused, so the
  baby freezes too. A stop request also unblocks it.

`run_session` is called with `caregiver=HumanCaregiver(...)`. The config's `caregiver.backend`
stays `scripted` for validation; the passed object is what is used (this already works because
`run_session` only calls `make_caregiver` when `caregiver is None`). Record `"human"` in the
session header by setting `header["caregiver_backend"]` from `getattr(caregiver, "name")` (this is
already what the code does).

Also allow watching instead of playing: `--caregiver scripted|ollama` runs the normal backends and
the browser only watches (the input box is disabled and says who the caregiver is). For those
backends, pace turns to `turn_seconds` in the face server (sleep the remainder inside `on_step`)
so the face is watchable.

### 4.3 The face server

`src/charith/baby/face/server.py`, stdlib only (`ThreadingHTTPServer`).

* `GET /` → `static/index.html`; `GET /static/<file>` → files from the static folder (reject `..`).
* `GET /events` → **Server-Sent Events** stream (`text/event-stream`). On connect, send one
  `hello` event, then one `turn` event per nursery turn. Keep a bounded list of subscriber
  queues; drop a subscriber whose queue is full instead of blocking the nursery thread.
* `POST /input` → JSON body as in 4.2, put on the HumanCaregiver inbox. Return 204. Reject bodies
  over 4 KB and unknown `kind`s with 400.
* `POST /control` → `{"kind": "pause", "on": bool}` or `{"kind": "stop"}`.
* Bind to `127.0.0.1` only (never `0.0.0.0`) unless `--host` is passed explicitly.

`hello` event payload (sent once; built from config and a `Nursery` with the same `code_seed`):

```json
{"world": {"width": 7, "height": 5, "seat": [3, 4]},
 "objects": [{"id": "ball", "name": "ball", "shape": "sphere", "colour": "red", "size": 1,
              "container": false, "movable": true}, ...],
 "caregiver_backend": "human", "turn_seconds": 1.0,
 "syllables": ["ba", "da", "ma", "ga", "a", "oo", "uh"]}
```

The browser may know toy names and colours: it is the evaluator/caregiver side, like the log.
CHARITH still never sees names.

`turn` event payload: the `rec` from 4.1 plus a `mind` block computed in `on_step` (only if a
learner is attached):

```json
"mind": {"bindings": 13, "new_binding": true,          // n_events went up this turn
         "gate_log": {"passed": 13, "not_joint": 40, ...},
         "grounded_shape": [{"word": "ball", "means": "sphere", "p": 0.9, "n": 6}, ...],
         "grounded_colour": [...],
         "segmented": ["look", "the", "ball"]}         // mind.words.words_in(heard), if heard
```

Decode codes to names with `stageb.decode_grounded(mind, world, kind)` using a `Nursery` built
from the same config (same `code_seed`). Limit each list to 12 rows.

### 4.4 The run script and config

`configs/face/default.yaml` (checked like the nursery config: unknown keys are errors):

```yaml
port: 8765
host: 127.0.0.1
turn_seconds: 1.0
caregiver: human          # human | scripted | ollama
learn: true               # attach Stage A + Stage B learners (InfantMind)
code_seed: 7              # stable perceptual codes, so a saved mind stays valid
mind_file: runs/face/mind.pkl   # load at start if present; save on stop and every 100 turns
max_turns: 100000
nursery_config: null      # e.g. configs/nursery/mixed_colours.yaml
babble_sound: true        # browser plays babble with speech synthesis
```

`scripts/face_run.py`:

* Args: `--config`, `--caregiver`, `--port`, `--no-learn`, `--fresh-mind` (ignore a saved mind),
  `--nursery-config`, `--seed` (default: current time), `--out` (default
  `runs/face/<UTC timestamp>/`).
* Build the nursery config with `load_config(nursery_config, overrides={"steps": max_turns,
  "world": {"code_seed": code_seed}})`.
* Build or load the `InfantMind` (pickle works; it was checked: a mind after 50 turns pickles to
  ~21 KB). Save atomically (write `.tmp`, then rename). Store `{"version": 1, "code_seed": ...,
  "git_commit": ..., "mind": mind}` and refuse to load a mind saved with a different `code_seed`.
* Run `run_session(cfg, seed, out_dir, learners=[mind], caregiver=..., on_step=..., stop=...)` in
  a background thread; run the HTTP server in the main thread; Ctrl+C sets `stop`, waits for the
  thread, saves the mind, prints where the log is.
* The session is logged exactly like any nursery session (`header.json`, `steps.jsonl`,
  `summary.json`), so Charith's own play sessions become data the reports can read.
* Print `Open http://localhost:8765 in Chrome or Edge` on start.

## 5. The 3D scene (browser)

Files: `static/index.html`, `static/face.js` (ES module), `static/style.css`. No build step, no npm.

### 5.1 Loading three.js

Use an import map pinned to one version, for example:

```html
<script type="importmap">
{"imports": {"three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
             "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"}}
</script>
```

Check the version exists on jsDelivr before pinning it. Use `OrbitControls` (limited angles) so the
person can turn the view a little, with the default camera at the caregiver's eye height, about
1 m in front of the baby, looking at its face.

### 5.2 Building the baby (procedural, no external model files)

Build it from three.js primitives with `MeshStandardMaterial` (soft skin tone, roughness ~0.8),
one hemisphere light plus one warm key light, soft shadows on the mat. Proportions of a
~9-month-old (this is what makes it read as a baby, not a small adult):

* **Head** large relative to the body: a sphere scaled (1.0, 1.05, 0.95), radius ~0.12 m. Big
  cranium; the face occupies the lower half.
* **Eyes** placed at the head's vertical middle (adults: higher relative to the cranium), wide
  apart, large: eyeball radius ~0.018 m, white sclera, big dark-brown iris disc and pupil on the
  front of each eyeball. Each eyeball is its own `Group` so it can rotate.
* **Upper eyelids**: a skin-coloured partial sphere shell over each eyeball, rotated to close.
* **Nose** small and button-like; **cheeks** two flattened spheres, slightly pink; **chin** small.
* **Mouth**: build it so its opening can be animated, e.g. a dark inner ellipse plus upper and
  lower lip tori whose scale and position are driven by two numbers, `open` (0..1) and `round`
  (0..1).
* **Eyebrows**: two thin, faint arcs that can rise (surprise) a few millimetres.
* **Ears** small, slightly back. A little wisp of hair is optional.
* **Body**: shoulders and a rounded torso (capsule), sitting; short **arms** as capsules ending in
  mitten-like **hands** (spheres). Arms are 2-bone chains so a hand can reach a point (simple
  analytic two-bone IK in the arm's plane is enough).

Expose it as one class, `Baby`, with methods the turn handler calls: `lookAt(point3, eyeContact)`,
`blink()`, `setMouth(open, round)`, `reachTo(point3)`, `hold(toyMesh)`, `shake()`, `drop()`,
`surprise()`, `idle(dt)`.

### 5.3 The play mat and toys

* Map the 7x5 nursery grid onto a mat in front of the baby. The seat cell (3,4) is the baby's
  position; row 4 is nearest the baby, row 0 is farthest (nearest the person). Cell size ~0.12 m.
  Draw faint grid lines so the grid is readable but not ugly.
* Toys from the `hello` objects, by shape: `sphere` = ball; `cylinder` = cup (open top, hollow);
  `duck` = body sphere + head sphere + beak cone; `cube` = block; `box` = a big open box. Colour
  from `colour` (use soft toy colours, not pure RGB). Size 3 objects are bigger.
* Every turn, place each toy from `rec.world`: `place` gives the cell; `inside` means put it
  inside that container (hidden if the container is opaque: the record's `visible` is the truth);
  `on` means stack it on top; `held` means attach it to the baby's hands. Tween positions over
  ~0.4 s rather than jumping.
* Show the caregiver's actions visibly: `point` = a translucent arrow/hand marker over the toy
  for 1 s; `show` = the toy moves near the baby (the world already says where); `give` = it lands
  in the baby's hands.

### 5.4 Mapping CHARITH's state to the face (the core of the task)

Apply these on every `turn` event. Everything comes from the record:

| Record field | Face behaviour |
|---|---|
| `infant.gaze` = object id | Both eyes rotate to that toy's 3D position (clamp rotation to ±35° yaw, ±25° pitch). The head turns toward it too, by ~30% of the angle, with a slower ease, so eyes lead and head follows, as infants do. |
| `infant.gaze` = `"face"` | Eye contact: the eyes aim at the camera position, head turns to the camera. This is the moment the person should feel looked at. |
| `infant.dominance` | Low (< 0.4): add small random saccade jitter (±3°) every 200–400 ms. High (≥ 0.7): steady fixation. |
| `attention_top` | Not shown on the face. Show it in the panel as three small bars. |
| `infant.action` = `reach` + event `GRASP` | The arm nearer the toy reaches to it (0.4 s), then returns with the toy in the hand. |
| `reach` with no `GRASP` | Reach toward the target, fall short, come back (the toy was out of reach). |
| `push` + event `MOVE` | Hand moves to the toy, toy slides to its new cell. |
| `shake` | Held toy and both hands oscillate (3 cycles, 0.5 s). |
| `drop` + `RELEASE` / `CONTAIN` | Hands open, toy falls to the seat cell or into the container. |
| `infant.vocalisation` (e.g. `"baba"`, `"oo"`) | Lip-sync: split into syllables from the `hello.syllables` list. For each syllable: consonants `b`, `m` = lips closed then open; `d`, `g` = mouth half open; vowel `a` = open 0.8, round 0.1; `oo` = open 0.4, round 0.9; `uh` = open 0.5, round 0.3. ~180 ms per syllable. If `babble_sound` is on, speak the syllables with `speechSynthesis` (pitch 1.8–2.0, rate 0.9). Show the babble as a speech bubble. |
| `caregiver.utterance` | Shown as the caregiver's speech bubble at the bottom. Do not speak it aloud when the human typed it. Speak it aloud (normal pitch) in watch mode. |
| `caregiver.attending_to` | Draw a soft highlight ring under the toy the caregiver attends to, because CHARITH sees the caregiver's head direction (flag `infant_sees_caregiver_gaze`). |
| `measures.joint_attention` | When true, the ring and the baby's gaze target both glow (same toy, shared attention). |
| `mind.new_binding` | A word-thing pair passed the gate: eyebrows up and eyes a little wider for 0.6 s (`surprise()`), and the panel flashes the word(s) and the toy. This is the only "emotion" in the face, and it is grounded in a real learning event. |
| no event for 3–6 s | Idle: blink every 2–6 s (random), tiny breathing motion of shoulders. Idle motion must never move the gaze target. |

Do **not** add smiles, crying, laughter or any expression the simulation does not produce. If you
think a cue is missing (for example, CHARITH has no "pleasure" signal), note it in the README as a
proposal for the learning code, don't fake it in the face.

### 5.5 The caregiver controls (side panel)

* **Text box + Say button** (Enter to send) → `POST /input {"kind":"say"}`.
* **Mic button**: uses `window.SpeechRecognition || window.webkitSpeechRecognition` (works in
  Chrome and Edge). Continuous mode, `en-US`, final results only, each final result sent as `say`.
  Show a clear "listening" indicator. If the API is missing, hide the button.
* **Clicking a toy** in the 3D view (raycast) → `look` at that toy and select it. **Clicking the
  baby** → `look` at `"baby"`. Show which one is selected.
* **Action buttons** acting on the selected toy: Point, Show, Give, Put in cup, Put in box, Put on…
  (Put on asks for a second click on the target toy). Disable buttons that make no sense for the
  selection (for example Give on the box, which is not movable). The server's world still
  validates; show `caregiver_action_error` as a small toast when it comes back.
* **Pause / Resume** and **Stop and save** buttons.
* **Panel readouts**: turn number; "CHARITH heard" (the `heard` letter stream, no spaces, exactly
  as CHARITH receives it); "CHARITH's cuts" (the `segmented` chunks); attention bars; the gate
  tally; the grounded words table (`word → toy shape/colour, p, n`); a running count of bindings.

## 6. Tests (pytest, no browser needed)

Put them in `tests/baby/face/`. All must pass with `python -m pytest tests/baby/face -q`, and the
existing suite must still pass.

1. `test_observer_hook.py`: the hook changes nothing (4.1).
2. `test_human_caregiver.py`: with a fake clock or `turn_seconds=0.05`:
   * nothing in the inbox → `utterance None`, `action None`, `attending_to "baby"`;
   * two `say` in one tick → joined;
   * `look` is sticky across ticks;
   * only the last `act` in a tick is used;
   * an invalid action (give the box) reaches the world and is logged as an error, the run goes on;
   * pause blocks and resume releases; stop ends `run_session` cleanly.
3. `test_server.py`: start the server on port 0 in a thread with a short scripted session;
   `GET /` returns HTML; `/events` yields a `hello` then `turn` events whose JSON has
   `infant.gaze`, `world` and (with learning on) `mind`; `POST /input` with a bad `kind` → 400,
   with 5 KB → 400 (or 413); static path traversal (`/static/../x`) → 404.
4. `test_mind_persistence.py`: run 50 turns with a learner, save, load, check `n_events` and
   `grounded()` are equal; loading with a different `code_seed` raises.
5. `test_face_isolation.py`: `grep`-style check that no module under `nursery/` or `language/`
   imports `charith.baby.face`.

Manual check (write the steps in `docs/face3d.md`): start with `--caregiver scripted`, confirm the
eyes track the toys and make eye contact on `"face"` turns, reaches line up with `GRASP` events,
babble lip-syncs; then switch to `--caregiver human`, say "look, the ball!" while the ball is held,
and confirm the gate panel and `surprise()` fire on a binding.

## 7. Documentation to write

`docs/face3d.md`: what it is, the rules it obeys (section 2), how to run it on Windows
(`python scripts/face_run.py`, then open the URL in Chrome or Edge; the mic needs the browser's
permission), the controls, what each face behaviour means (table 5.4), where logs and the saved
mind go, and known limits (below). Add one line to `README.md` pointing to it.

## 8. Known limits to state honestly (don't paper over them)

* CHARITH has no emotional state yet, so the face has no expressions beyond the gate "aha".
* CHARITH does not say words yet; the mouth only babbles the configured syllables.
* Attention does not yet use words: hearing "ball" does not make CHARITH look at the ball. The
  panel can show `mind.words.comprehend(heard, percept)` as "CHARITH would pick: …" for
  information, but must not move the eyes with it.
* One fixed room (the 7x5 nursery). The 3D mat mirrors it exactly; it is not a free 3D world.

## 9. Later (do not build now)

* An Unreal Engine 5 front end (Charith has mentioned a UE5 body) can reuse the same `/events`
  and `/input` protocol unchanged: the Python side stays the source of truth.
* A real infant head model (glTF with blend shapes for jaw, lips, brows, lids) could replace the
  procedural head; keep the `Baby` method interface so the mapping in 5.4 doesn't change.

## 10. Acceptance checklist (the PR is done when all are true)

- [ ] `python scripts/face_run.py` starts, prints the URL, serves the page on 127.0.0.1:8765.
- [ ] The baby is clearly an infant (head, eye position and size per 5.2) and the toys match the
      nursery config, in the right cells, updated every turn.
- [ ] Eyes and head follow `infant.gaze`; `"face"` gives eye contact with the camera.
- [ ] Reach, grasp, push, shake, drop and babble animate exactly when the record says so.
- [ ] Typing or speaking reaches CHARITH as the next turn's `heard`; clicking sets the caregiver's
      look; action buttons change the world, and errors are shown.
- [ ] The gate flash fires only on turns where `mind.words.n_events` increased.
- [ ] Watch mode works with `--caregiver scripted` (and `ollama` if Ollama is up).
- [ ] Mind saves on stop and reloads next time; sessions log to `runs/face/<timestamp>/`.
- [ ] All new tests and the existing suite pass; nothing in `nursery/` or `language/` imports
      `face/`; the only change to existing code is the `on_step`/`stop` hook.
- [ ] `docs/face3d.md` written; README links to it.
- [ ] No LLM call anywhere in the face path; no new Python dependencies.
