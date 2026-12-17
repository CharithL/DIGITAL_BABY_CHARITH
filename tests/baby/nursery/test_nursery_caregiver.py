import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from charith.baby.nursery.caregiver import RESPONSE_SCHEMA, parse_reply
from charith.baby.nursery.config import load_config
from charith.baby.nursery.session import run_session


class FakeOllama:
    """A stand-in for Ollama's /api/chat that records requests and returns canned replies."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, body))
                content = outer.replies[(len(outer.requests) - 1) % len(outer.replies)]
                data = json.dumps({"model": body["model"], "message": {"role": "assistant", "content": content},
                                   "eval_count": 9}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


@pytest.fixture
def ollama():
    good = json.dumps({"attending_to": "duck", "utterance": "Look, the duck!",
                       "action": {"type": "point", "object": "duck"}})
    fake = FakeOllama([good, "not json at all", json.dumps({"attending_to": "dragon", "utterance": "hi",
                                                            "action": {"type": "none"}})])
    yield fake
    fake.close()


def test_parse_reply_validates():
    ids = {"duck", "ball"}
    assert parse_reply('{"attending_to":"duck","utterance":" duck! ","action":{"type":"none"}}', ids) \
        == ("duck", "duck!", None, None)
    att, utt, act, err = parse_reply('{"attending_to":"zebra","utterance":null,"action":{"type":"give","object":"ball"}}', ids)
    assert att is None and err and act == {"type": "give", "object": "ball"}
    assert parse_reply("{oops", ids)[3].startswith("bad JSON")


@pytest.mark.parametrize("utt,why", [
    ("big box}'}\noriously", "plain speech"),            # JSON debris from the first live run
    ("look at the 大 box", "plain speech"),
    ("give me block2", "id"),
    ("look duck yellow duck here look duck yellow duck more duck", "max_words"),
    ("```json", "plain speech"),
])
def test_parse_reply_rejects_bad_speech(utt, why):
    att, said, act, err = parse_reply(json.dumps({"attending_to": "duck", "utterance": utt,
                                                  "action": {"type": "point", "object": "duck"}}), {"duck"})
    assert said is None and why in err
    assert att == "duck" and act == {"type": "point", "object": "duck"}   # the rest of the reply is kept


def test_parse_reply_keeps_normal_baby_talk():
    for utt in ("Look, the ball!", "you have the duck", "uh-oh! where did it go?", "that's a cup"):
        assert parse_reply(json.dumps({"attending_to": "baby", "utterance": utt, "action": {"type": "none"}}),
                           set())[1] == utt


def test_ollama_session_request_and_log(ollama, tmp_path):
    cfg = load_config(overrides={"steps": 6, "caregiver": {"backend": "ollama", "ollama": {
        "host": ollama.url, "model": "fake:1b", "retries": 0}}})
    s = run_session(cfg, seed=4, out_dir=tmp_path)
    path, body = ollama.requests[0]
    assert path == "/api/chat"
    assert body["model"] == "fake:1b" and body["stream"] is False and body["think"] is False
    assert body["format"] == RESPONSE_SCHEMA
    assert body["options"]["seed"] == 4 + 1
    assert "Scene" in body["messages"][1]["content"] and "duck" in body["messages"][1]["content"]
    recs = [json.loads(l) for l in open(tmp_path / "steps.jsonl")]
    assert recs[0]["caregiver"]["utterance"] == "Look, the duck!"
    assert recs[0]["caregiver"]["raw"] and recs[0]["caregiver"]["meta"]["eval_count"] == 9
    assert recs[1]["caregiver"]["error"].startswith("bad JSON") and recs[1]["caregiver"]["utterance"] is None
    assert recs[2]["caregiver"]["attending_to"] is None and "dragon" in recs[2]["caregiver"]["error"]
    assert recs[1]["infant"]["heard"] == "looktheduck"     # last turn's speech, no word gaps
    assert s["caregiver_errors"] == 4 and s["caregiver_model"] == "fake:1b"


def test_ollama_unreachable_is_logged_not_fatal(tmp_path):
    cfg = load_config(overrides={"steps": 2, "caregiver": {"backend": "ollama", "ollama": {
        "host": "http://127.0.0.1:9", "retries": 0, "timeout_s": 2}}})
    s = run_session(cfg, seed=1, out_dir=tmp_path)
    assert s["caregiver_errors"] == 2 and s["caregiver_utterances"] == 0


def test_caregiver_actions_flag_reaches_prompt(ollama):
    from charith.baby.nursery.caregiver import OllamaCaregiver
    import numpy as np
    cfg = load_config(overrides={"flags": {"caregiver_actions": False}})
    assert "only talk" in OllamaCaregiver(cfg, np.random.default_rng(0)).system


def test_llm_action_rate_and_cooldown():
    from charith.baby.nursery.caregiver import OllamaCaregiver
    import numpy as np
    cfg = load_config(overrides={"caregiver": {"llm_action_rate": 0.2, "llm_action_cooldown": 3}})
    cg = OllamaCaregiver(cfg, np.random.default_rng(0))
    kept = [cg.limit_action(t, {"type": "point", "object": f"o{t % 7}"})[0] for t in range(1, 2001)]
    rate = sum(k is not None for k in kept) / len(kept)
    assert 0.15 < rate < 0.25
    cg = OllamaCaregiver(load_config(overrides={"caregiver": {"llm_action_rate": 1.0}}), np.random.default_rng(0))
    assert cg.limit_action(1, {"type": "point", "object": "duck"})[0] is not None
    act, why = cg.limit_action(3, {"type": "point", "object": "duck"})
    assert act is None and why["reason"] == "cooldown"
    assert cg.limit_action(5, {"type": "point", "object": "duck"})[0] is not None
    assert cg.limit_action(6, {"type": "point", "object": "ball"})[0] is not None


def test_bare_word_turns_reach_the_prompt():
    from charith.baby.nursery.caregiver import BARE_WORD_LINE, OllamaCaregiver
    import numpy as np
    from charith.baby.nursery.caregiver import CaregiverView
    v = CaregiverView(t=1, scene=[], baby_looking_at=None, baby_did=None, baby_action=None,
                      baby_said=None, events=[], history=[], support=1.0)
    off = OllamaCaregiver(load_config(overrides={"flags": {"caregiver_bare_words": False}}),
                          np.random.default_rng(0), seed=3)
    on = OllamaCaregiver(load_config(overrides={"flags": {"caregiver_bare_words": True},
                                                "caregiver": {"bare_word_rate": 0.15}}),
                         np.random.default_rng(0), seed=3)
    asked = []
    for _ in range(400):
        on.bare_turn = on.bare.now()
        asked.append(BARE_WORD_LINE in on.request_body(v)["messages"][1]["content"])
        off.bare_turn = off.bare.now()
        assert BARE_WORD_LINE not in off.request_body(v)["messages"][1]["content"]
    assert 0.1 < sum(asked) / len(asked) < 0.2
