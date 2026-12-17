from http.client import HTTPConnection
import json
import queue
import threading

import pytest

from charith.baby.face.config import face_config, nursery_config
from charith.baby.face.mind import new_mind
from charith.baby.face.server import FaceServer, FaceSession
from charith.baby.nursery.session import run_session


@pytest.fixture
def server():
    face = face_config(overrides={"caregiver": "scripted", "turn_seconds": 0.02, "max_turns": 4})
    cfg = nursery_config(face)
    session = FaceSession(cfg, face, new_mind())
    with FaceServer(("127.0.0.1", 0), session) as http:
        thread = threading.Thread(target=http.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield http, cfg
        finally:
            session.control({"kind": "stop"})
            http.shutdown()
            thread.join()


def request(http, method, path, body=None):
    conn = HTTPConnection(*http.server_address, timeout=3)
    conn.request(method, path, body)
    return conn.getresponse()


def event(stream, kind):
    assert stream.readline().strip() == f"event: {kind}".encode()
    payload = json.loads(stream.readline().removeprefix(b"data: "))
    assert stream.readline() == b"\n"
    return payload


def test_stream(server):
    http, cfg = server
    session = http.session
    with request(http, "GET", "/events") as stream:
        assert stream.getheader("Content-Type") == "text/event-stream"
        hello = event(stream, "hello")
        assert hello["world"]["seat"] == [3, 4]
        assert hello["caregiver_backend"] == "scripted"
        thread = threading.Thread(target=run_session, args=(cfg, 1),
                                  kwargs=dict(learners=[session.readout.mind], on_step=session.on_step))
        thread.start()
        for t in range(1, 5):
            rec = event(stream, "turn")
            assert rec["t"] == t
            assert rec["infant"]["gaze"] and rec["world"]
            assert "bindings" in rec["mind"]
        thread.join(2)
        assert not thread.is_alive()
        session.finish(True)
        assert event(stream, "end")["saved"]


def test_http(server):
    http, _ = server
    with request(http, "GET", "/") as response:
        assert response.status == 200 and b"<html" in response.read()
    for path in ("/static/../x", "/static/%2e%2e/server.py", "/static/..%5Cserver.py"):
        assert request(http, "GET", path).status == 404
    for body in (b'{"kind":"other"}', b"x" * 5120, b'null', b'[]', b'{'):
        assert request(http, "POST", "/input", body).status == 400
    assert request(http, "POST", "/control", b'{"kind":"pause","on":1}').status == 400
    assert request(http, "POST", "/control", b'{"kind":"pause","on":true}').status == 204
    assert http.session.paused
    assert request(http, "POST", "/control", b'{"kind":"stop"}').status == 204
    assert http.session.stop.is_set()


def test_http_human_no_learner(server):
    http, cfg = server
    session = http.session = FaceSession(cfg, face_config(overrides={"turn_seconds": 0.02}))
    assert request(http, "POST", "/input", b'{"kind":"say","text":"hi"}').status == 204
    seen = []
    run_session(cfg, 1, caregiver=session.human, on_step=seen.append)
    assert seen[1]["infant"]["heard"] == "hi"
    session.on_step(seen[0])
    assert "mind" not in session.latest


def test_bounded_subscriptions(server):
    http, _ = server
    session = http.session
    clients = [session.subscribe() for _ in range(16)]
    with pytest.raises(queue.Full):
        session.subscribe()
    for _ in range(32):
        session.control({"kind": "pause", "on": True})
    assert not session.subscribers
    assert all(client.get_nowait() is None for client in clients)
