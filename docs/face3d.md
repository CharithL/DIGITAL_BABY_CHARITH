# Play with CHARITH in 3D

The 3D nursery lets you take the caregiver's turn and see what CHARITH is looking at, doing and
learning. The browser follows the same [nursery](nursery.md) session that produces the experiment
logs. You can also watch a scripted caregiver or a local Ollama caregiver.

## Start on Windows

From the repository root, using the project's Python 3.11+ environment, run this in PowerShell.

```powershell
python scripts/face_run.py
```

Open **http://localhost:8765** in Chrome or Edge. The default is one turn per second, with you as
the caregiver and learning enabled. The simulation starts when the script starts. Closing the tab
leaves it running. Use **Stop and save** or press **Ctrl+C** in PowerShell to end the session.

On a new checkout, install the project's existing dependencies once with
`python -m pip install -e .`. The face adds no Python dependencies or build step. The browser needs
WebGL 2 and access to jsDelivr for Three.js 0.170.0 and its matching controls and geometry modules.
It may require a click before allowing audio.

### Start from CHARITH's trained brain

The brain CHARITH grew in Stage B test 5 run B (live qwen3:14b caregiver, mixed-colours nursery,
seeds 51-54, 600 turns, 129 gated word bindings) is saved in `checkpoints/minds/t5_B.pkl`. It was
raised in the mixed-colours room, so start the face in that room:

```powershell
python scripts/face_run.py --from-mind checkpoints/minds/t5_B.pkl --nursery-config configs/nursery/mixed_colours.yaml
```

The checkpoint is only read. Your play continues in the face's own `runs/face/mind.pkl`, which
lists every session it lived through (the four Stage B sessions, then yours). Next time, run
`python scripts/face_run.py --nursery-config configs/nursery/mixed_colours.yaml` to carry on
where you stopped. See [face3d_integration.md](face3d_integration.md) for what in the face is
learned and what is built in.

## Play

1. **Look** by clicking a toy or choosing it from the list. The selection persists. Click CHARITH
   to look back at the baby. You can select hidden toys in the list to bring them back.
2. **Say** something and press Enter, or click **Say**. Try "look, the ball!" The nursery combines
   utterances within a turn, limits them to the configured word count (eight by default), and
   delivers the sound stream on the next turn. With the usual settings, CHARITH hears
   `looktheball`. The caregiver's bubble shows what you said.
3. **Speak** with the microphone button if your browser supports speech recognition. Allow
   microphone access. While **Listening** is visible, final US English transcripts are sent as
   speech. Click again to stop. The browser may use an online recognition service. Type instead
   if you want to keep speech off that service.
4. **Point** marks the selected toy. **Show** brings it within reach. **Give** puts it in CHARITH's
   hands. **Put in cup** and **Put in box** hide a toy inside an opaque container. **Put on…**
   waits for you to click or select a second toy. If there are multiple cups, choose a cup in
   the same way. Escape cancels a pending placement. Only the last action in a turn is used.
   The nursery validates it and displays any error in the scene.
5. Drag to turn the view slightly. Use the circular arrow to reset the camera and the corners
   button for full screen. The speaker button toggles sound. **Pause** freezes the session until
   **Resume**. A stop request lets a turn already in progress finish.

## Read the face and panel

| Nursery or learner signal | What you see |
|---|---|
| Gaze at a toy | The eyes lead, limited to 35° sideways and 25° vertically. The head follows about 30% of the turn. |
| Gaze at `face` | CHARITH looks at the camera, including when you turn the view. |
| Dominance below 0.4 | Small eye movements of up to 3° every 200–400 ms. A strong fixation stays steady. |
| Top three attention probabilities | Three bars show the leading candidates. CHARITH samples a gaze, so it can look at a lower-ranked toy. |
| Reach and `GRASP` | The nearer arm reaches to the toy, then brings it back. A failed reach falls short. |
| Push and `MOVE` | The hand reaches out and the toy slides to the new cell. |
| Shake | The held toy and both hands move through three cycles in half a second. |
| Drop and `RELEASE` or `CONTAIN` | The hands open and the toy falls to the seat or into the container. |
| Babble | The mouth follows the configured syllables, about 180 ms each. A bubble shows the actual vocalisation. Optional speech synthesis uses a high pitch. |
| Caregiver speech | The bottom bubble shows the utterance. Only a watched caregiver is read aloud. |
| Caregiver gaze and joint attention | A ring marks the attended toy. Shared attention lights up the ring and toy. The nursery flag `infant_sees_caregiver_gaze` controls whether CHARITH perceives your gaze. |
| World snapshot | The mat shows the 7 × 5 grid. Row 4 is nearest CHARITH. Toys sharing a cell can be offset slightly within it for selection. Stacks follow their supports. Visibility follows the record. |
| New [Stage B](stageB.md) binding | Brows rise and eyes widen for 0.6 s. The gate flashes the chunks and the toy attended to **one turn earlier**, when the speech was produced. |
| Idle | Small breathing motions and blinks every 2–6 seconds leave the gaze target unchanged. |

**CHARITH heard** shows the exact input stream. **CHARITH’s cuts** shows the
[Stage A](stageA.md) chunks. Expand **Attention gate** to see why attempted bindings were
blocked. The flash follows an increase in the learner's binding count. A joint look or a
`gate_candidate` in the log alone cannot trigger it. Even a fragment can be bound.

**Grounded words** lists up to 12 high-scoring entries for the selected feature. Switch between
shape and colour. The value **p** is the estimated probability of the feature given the chunk,
and **n** counts bindings for that chunk. Several bindings can be needed before a word qualifies.
These names are decoded for the caregiver using the same perceptual code seed.

## Modes and settings

```powershell
python scripts/face_run.py --caregiver scripted --seed 1
python scripts/face_run.py --caregiver human --fresh-mind
python scripts/face_run.py --nursery-config configs/nursery/mixed_colours.yaml
python scripts/face_run.py --no-learn --port 8766
python scripts/face_run.py --caregiver ollama
```

Watch modes disable caregiver input. Only choose **ollama** if your local server and the model
configured in the nursery are available. An in-flight model request can delay the next turn or
shutdown. The default human mode and scripted mode make no Ollama calls.

See [the face defaults](../configs/face/default.yaml). Use `--config path/to/settings.yaml` for
a partial YAML override. Unknown keys are errors. A custom nursery file overrides the normal
[nursery settings](../configs/nursery/default.yaml). The face sets the turn limit, code seed and
backend. The session seed defaults to the current time. The server binds only to 127.0.0.1
unless you explicitly pass `--host`. It has no authentication. Keep it on loopback for private use.

## Logs and learning

* The usual `header.json`, `steps.jsonl` and `summary.json` go to
  `runs/face/<UTC timestamp>/`. Use `--out path/to/folder` for a different session directory.
  Read a session with `python scripts/nursery_report.py runs/face/<timestamp>`, substituting the
  actual folder name. Logs include typed text and microphone transcripts.
* With learning on, the two learners share one mind. The script loads `runs/face/mind.pkl` if
  present and replaces it atomically every 100 turns and at shutdown. The format is the shared
  brain checkpoint (`charith.baby.language.checkpoint`), with a readable `mind.pkl.json` beside it. Only load trusted
  local pickle files. A different `code_seed` is rejected. Use separate `mind_file` paths for
  independent experiments or rooms with different feature sets.
* **--fresh-mind** starts a new brain. An existing `mind_file` is first renamed to
  `mind.before_<timestamp>.pkl`, never overwritten; **--from-mind** does the same.
* Closing the PowerShell window (SIGBREAK) or a kill (SIGTERM) stops and saves like Ctrl+C.
  **--no-learn** leaves the file alone and disables the learner readouts.

## Boundaries

The nursery owns every turn. The optional observer emits a copy of the record with learner
readouts over `/events`. The browser sends caregiver actions to `/input` and session commands
to `/control`. The rendering code cannot select the infant's next action. Neither the nursery
nor the learners import the face. Only the opt-in runner starts the server.

An LLM can play the parent only. There is no model choosing expressions or providing CHARITH
with words. CHARITH has no emotional state yet. The brief gate cue is the only expression.
The mouth only babbles the configured syllables. Hearing "ball" can draw attention to the
speaker, but word meanings do not direct the eyes to the ball. The 3D view mirrors one fixed
grid room. Its geometry and hand contacts are approximations of discrete events.

## Manual check

1. Run `python scripts/face_run.py --caregiver scripted --seed 1`. Confirm the input names the
   scripted caregiver and is disabled. Compare **Looking at** with `infant.gaze` in
   `steps.jsonl`. Check eye contact on `face`, tracking on toy turns, and that a successful reach
   lines up with an infant `GRASP`. Check the lips and bubble against `infant.vocalisation`.
2. Pause, resume, then stop and save. Start `python scripts/face_run.py --caregiver human`.
   Select the ball, give it to CHARITH and say "look, the ball!" while both of you are looking
   at it. Check the next turn's heard stream. Repeat when the ball dominates attention if the
   gate stays closed. Confirm the gate flash and raised brows coincide with an increased count.
3. Put a toy in the box, show it again, and put it on a block. Check visibility and placement.
   Stop, restart and verify that the previous binding count returns without a new flash.

Run the automated checks with `python -m pytest tests/baby/face -q` and the full suite with
`python -m pytest -q`.
