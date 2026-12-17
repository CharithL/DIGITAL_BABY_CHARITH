import json
import queue
import threading

from charith.baby.face.human import HumanCaregiver
from charith.baby.nursery.config import load_config
from charith.baby.nursery.session import run_session


def test_empty_and_grouped_input():
    inbox = queue.Queue()
    human = HumanCaregiver(0.05, inbox)
    turn = human.turn(None)
    assert (turn.utterance, turn.action, turn.attending_to) == (None, None, "baby")
    assert turn.latency_s >= 0.045
    inbox.put({"kind": "say", "text": "look,"})
    inbox.put({"kind": "say", "text": "the ball!"})
    inbox.put({"kind": "look", "target": "ball"})
    inbox.put({"kind": "act", "type": "show", "object": "ball"})
    inbox.put({"kind": "act", "type": "put_in", "object": "ball", "target": "box"})
    turn = human.turn(None)
    assert turn.utterance == "look, the ball!"
    assert turn.action == {"type": "put_in", "object": "ball", "target": "box"}
    assert turn.attending_to == human.turn(None).attending_to == "ball"
    inbox.put({"kind": "say", "text": "block2! one two three four five six seven eight"})
    assert human.turn(None).utterance == "block2! one two three four five six seven"


def test_world_reports_errors_and_infant_hears_next_turn(tmp_path):
    human = HumanCaregiver(0.05, queue.Queue())
    human.inbox.put({"kind": "say", "text": "look, the ball!"})
    human.inbox.put({"kind": "act", "type": "give", "object": "box"})
    seen = []
    cfg = load_config(overrides={"steps": 2})
    run_session(cfg, 23, tmp_path, caregiver=human, on_step=seen.append)
    assert json.loads((tmp_path / "header.json").read_text())["caregiver_backend"] == "human"
    assert seen[0]["caregiver_action_error"] == "box can't be moved"
    assert seen[1]["infant"]["heard"] == "looktheball"


def test_pause_resume_and_stop(tmp_path):
    human = HumanCaregiver(0.05, queue.Queue())
    first_turn = threading.Event()
    human.inbox.put({"kind": "pause", "on": True})

    def pause_again(rec):
        human.inbox.put({"kind": "pause", "on": True})
        first_turn.set()

    thread = threading.Thread(target=run_session, args=(load_config(), 7, tmp_path),
                              kwargs=dict(caregiver=human, on_step=pause_again, stop=human.stop))
    thread.start()
    try:
        assert not first_turn.wait(0.2)
        human.inbox.put({"kind": "pause", "on": False})
        assert first_turn.wait(2)
        human.inbox.put({"kind": "stop"})
        thread.join(2)
        assert not thread.is_alive()
        assert json.loads((tmp_path / "summary.json").read_text())["turns"] == 2
    finally:
        human.stop.set()
        thread.join(2)
