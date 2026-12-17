"""Local HTTP interface and bounded, one-way streams from a nursery observer."""
from __future__ import annotations

import json
import mimetypes
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np

from ..language.words import InfantMind
from ..nursery.world import Nursery
from .human import HumanCaregiver
from .mind import Readout

STATIC = Path(__file__).parent / "static"


def _event(name: str, payload: dict) -> bytes:
    return f"event: {name}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n".encode()


class FaceSession:
    """Share immutable snapshots with browsers. Never block a turn on a slow reader."""

    def __init__(self, cfg: dict, face: dict, mind: InfantMind | None = None):
        world = Nursery(cfg, np.random.default_rng(0))  # same fixed code_seed
        self.readout = Readout(mind, world) if mind is not None else None
        self.seconds = face["turn_seconds"]
        self.stop = threading.Event()
        self.condition = threading.Condition()
        self.paused = False
        self.subscribers: set[queue.Queue] = set()
        self.latest = None
        self.human = None
        if face["caregiver"] == "human":
            self.human = HumanCaregiver(self.seconds, queue.Queue(maxsize=256),
                                        max_words=cfg["caregiver"]["max_words"], stop=self.stop)
        self.hello = {
            "world": {"width": world.width, "height": world.height, "seat": world.seat},
            "objects": [{"id": o.oid, "name": o.name, "shape": o.shape, "colour": o.colour,
                         "size": o.size, "container": o.container, "movable": o.movable}
                        for o in world.objects.values()],
            "initial": world.snapshot(), "caregiver_backend": face["caregiver"],
            "turn_seconds": self.seconds, "syllables": cfg["infant"]["syllables"],
            "babble_sound": face["babble_sound"], "learn": mind is not None,
            "actions": cfg["flags"]["caregiver_actions"],
        }
        self.last_tick = time.monotonic()

    def subscribe(self) -> queue.Queue:
        with self.condition:
            if len(self.subscribers) >= 16:
                raise queue.Full
            client = queue.Queue(maxsize=32)
            client.put_nowait(_event("hello", {**self.hello, "paused": self.paused,
                                               "current": self.latest}))
            self.subscribers.add(client)
            return client

    def unsubscribe(self, client: queue.Queue) -> None:
        with self.condition:
            self.subscribers.discard(client)

    def _broadcast(self, name: str, payload: dict) -> None:
        data = _event(name, payload)
        for client in self.subscribers.copy():
            try:
                client.put_nowait(data)
            except queue.Full:
                self.subscribers.discard(client)
                # Wake the writer and close its connection. EventSource can reconnect.
                while True:
                    try:
                        client.get_nowait()
                    except queue.Empty:
                        break
                client.put_nowait(None)

    def on_step(self, rec: dict) -> None:
        payload = dict(rec)
        if self.readout is not None:
            payload["mind"] = self.readout.turn(rec["infant"])
        with self.condition:
            self.latest = payload
            self._broadcast("turn", payload)
            if self.human is None:
                # Include time already spent waiting for the scripted or Ollama parent.
                deadline = self.last_tick + self.seconds
                while not self.stop.is_set():
                    remaining = deadline - time.monotonic()
                    if not self.paused and remaining <= 0:
                        break
                    self.condition.wait(0.1 if self.paused else min(0.1, remaining))
                self.last_tick = time.monotonic()

    def control(self, msg: dict) -> None:
        with self.condition:
            if msg["kind"] == "stop":
                self.stop.set()
            else:
                if self.human:
                    self.human.inbox.put_nowait(msg)
                self.paused = msg["on"]
                self._broadcast("state", {"paused": self.paused})
            self.condition.notify_all()

    def finish(self, success: bool) -> None:
        with self.condition:
            self.stop.set()
            self._broadcast("end", {"saved": success})

    def input(self, msg: dict) -> None:
        if self.human is None:
            raise ValueError("watch mode")
        kind = msg["kind"]
        if kind == "say":
            if not isinstance(msg.get("text"), str):
                raise ValueError("expected text")
        elif kind == "look":
            if msg.get("target") not in ["baby", *(o["id"] for o in self.hello["objects"])]:
                raise ValueError("unknown target")
        elif kind == "act":
            if not all(isinstance(msg.get(k), str) for k in ("type", "object")) or (
                    msg.get("target") is not None and not isinstance(msg["target"], str)):
                raise ValueError("invalid action fields")
            # The nursery rejects self and direct cycles. Prevent longer loops in
            # place_of(), which follows an arbitrary chain of supporting objects.
            if self.latest and msg["type"] in ("put_in", "put_on"):
                parents = {o["id"]: o["inside"] or o["on"] for o in self.latest["world"]}
                parent = parents.get(msg.get("target"))
                while parent:
                    parent = parents.get(parent)
                    if parent == msg["object"]:
                        raise ValueError("circular placement")
        else:
            raise ValueError("unknown input")
        self.human.inbox.put_nowait(msg)


class FaceServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], session: FaceSession):
        self.session = session
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    server: FaceServer

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        if path == "/events":
            return self.events()
        if path == "/":
            path = "/static/index.html"
        filename = path.removeprefix("/static/")
        if (not path.startswith("/static/") or not filename or ".." in filename
                or any(c in filename for c in "/\\:\x00") or not (STATIC / filename).is_file()):
            return self.send_error(404)
        body = (STATIC / filename).read_bytes()
        mime = "text/javascript" if filename.endswith(".js") else mimetypes.guess_type(filename)[0]
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def events(self):
        session = self.server.session
        try:
            client = session.subscribe()
        except queue.Full:
            return self.send_error(503)
        try:
            self.connection.settimeout(10)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            while True:
                try:
                    data = client.get(timeout=10)
                except queue.Empty:
                    data = b": keepalive\n\n"
                if data is None:
                    return
                self.wfile.write(data)
                if data.startswith(b"event: end\n"):
                    return
        except OSError:
            pass  # client closed the tab, or timed out
        finally:
            session.unsubscribe(client)

    def do_POST(self):
        if self.path not in ("/input", "/control"):
            return self.send_error(404)
        origin = self.headers.get("Origin")
        if origin and origin != "http://" + self.headers.get("Host", ""):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4096:
                raise ValueError("expected 1 to 4096 bytes")
            msg = json.loads(self.rfile.read(size).decode("utf-8"))
            if not isinstance(msg, dict) or "kind" not in msg:
                raise ValueError("expected a message with kind")
            if self.path == "/input":
                self.server.session.input(msg)
            elif msg["kind"] == "stop" or (msg["kind"] == "pause" and type(msg.get("on")) is bool):
                self.server.session.control(msg)
            else:
                raise ValueError("unknown control")
        except (ValueError, RecursionError):
            return self.send_error(400)
        except queue.Full:
            return self.send_error(503)
        self.send_response(204)
        self.end_headers()
