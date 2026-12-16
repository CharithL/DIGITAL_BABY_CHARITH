import json

from charith.baby.nursery.config import ConfigError, load_config
from charith.baby.nursery.infant import hear
from charith.baby.nursery.report import load_steps, summarise, transcript
from charith.baby.nursery.session import run_session

import pytest


def test_unknown_key_rejected():
    with pytest.raises(ConfigError):
        load_config(overrides={"flags": {"telepathy": True}})
    with pytest.raises(ConfigError):
        load_config(overrides={"caregiver": {"backend": "replay"}})


def test_hear_strips_boundaries():
    assert hear("Look, the BALL!", False) == "looktheball"
    assert hear("Look, the BALL!", True) == "look the ball"
    assert hear(None, False) == ""


def test_deterministic_and_logged(tmp_path):
    cfg = load_config(overrides={"steps": 60})
    a = run_session(cfg, 7, tmp_path / "a")
    b = run_session(cfg, 7, tmp_path / "b")
    assert a == b
    assert (tmp_path / "a" / "steps.jsonl").read_text() == (tmp_path / "b" / "steps.jsonl").read_text()
    h = json.loads((tmp_path / "a" / "header.json").read_text())
    assert h["seed"] == 7 and h["config"]["steps"] == 60 and len(h["slot_to_object"]) == 6
    recs = load_steps(tmp_path / "a")
    assert len(recs) == 60 and summarise(recs) == {k: v for k, v in a.items() if k in summarise(recs)}
    r = recs[0]
    for k in ("gaze", "attention_top", "dominance", "action", "vocalisation", "heard"):
        assert k in r["infant"]
    for k in ("attending_to", "utterance", "action", "backend"):
        assert k in r["caregiver"]
    assert "J" in transcript(recs) or "caregiver" in transcript(recs)


def test_caregiver_text_never_reaches_infant_except_as_sound(tmp_path):
    seen = []

    class Spy:
        def observe(self, t, percept, heard, own):
            seen.append((percept, heard))

    cfg = load_config(overrides={"steps": 40})
    run_session(cfg, 3, learners=[Spy()])
    names = {"ball", "cup", "duck", "block", "box"}
    for percept, heard in seen:
        assert " " not in heard
        for d in percept:
            assert not any(isinstance(v, str) for v in d.values())
    assert any(heard for _, heard in seen)


def test_replay_reproduces_speech_without_contingency(tmp_path):
    cfg = load_config(overrides={"steps": 80})
    run_session(cfg, 1, tmp_path / "live")
    rcfg = load_config(overrides={"steps": 80, "caregiver": {"backend": "replay",
                                                             "replay_log": str(tmp_path / "live" / "steps.jsonl")}})
    rep = run_session(rcfg, 2, tmp_path / "rep")
    live = load_steps(tmp_path / "live")
    rr = load_steps(tmp_path / "rep")
    assert [r["caregiver"]["utterance"] for r in live] == [r["caregiver"]["utterance"] for r in rr]
    assert rep["contingent_rate"] == 0 and rep["gate_candidates"] == 0
