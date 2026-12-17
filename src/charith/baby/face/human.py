"""A human parent using the nursery's normal caregiver interface."""
from __future__ import annotations

import queue
import threading
import time

from ..nursery.caregiver import CaregiverTurn, CaregiverView, check_utterance


class HumanCaregiver:
    name = "human"

    def __init__(self, turn_seconds: float, inbox: queue.Queue, *, max_words: int = 8,
                 stop: threading.Event | None = None):
        self.turn_seconds = turn_seconds
        self.inbox = inbox
        self.max_words = max_words
        self.stop = stop or threading.Event()
        self.look = "baby"

    def turn(self, v: CaregiverView) -> CaregiverTurn:
        start = time.monotonic()
        deadline = start + self.turn_seconds
        paused_at = None
        speech = []
        action = None
        while not self.stop.is_set():
            remaining = deadline - time.monotonic()
            if paused_at is None and remaining <= 0:
                break
            # A stop event can also be set directly (e.g. Ctrl+C while paused).
            try:
                msg = self.inbox.get(timeout=0.05 if paused_at is not None else min(0.05, remaining))
            except queue.Empty:
                continue
            kind = msg["kind"]
            if kind == "pause":
                if msg["on"] and paused_at is None:
                    paused_at = time.monotonic()
                elif not msg["on"] and paused_at is not None:
                    deadline += time.monotonic() - paused_at
                    paused_at = None
            elif kind == "stop":
                self.stop.set()
            elif kind == "say":
                speech.append(msg["text"].strip())
            elif kind == "look":
                self.look = msg["target"]
            elif kind == "act":
                action = {k: msg[k] for k in ("type", "object", "target") if k in msg}
        utterance = " ".join(speech).strip()
        if check_utterance(utterance, self.max_words):
            utterance = " ".join(utterance.split()[:self.max_words])
        return CaregiverTurn(self.look, utterance or None, action, self.name,
                             latency_s=time.monotonic() - start)
