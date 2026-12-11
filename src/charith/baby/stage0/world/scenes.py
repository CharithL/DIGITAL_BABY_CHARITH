"""Synthetic visual scenes after birth: moving bars and blobs on a 16 x 16 frame."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..seeds import rng_state, set_rng_state


class MovingScenes:
    def __init__(self, P: Mapping[str, Any], rng: np.random.Generator, shape=(16, 16)):
        self.shape = shape
        self.rng = rng
        self.n_objects = int(P["objects"])
        self.speed = float(P["speed"])
        self.bar_width = float(P["bar_width"])
        self.blob_sigma = float(P["blob_sigma"])
        self.brightness = float(P["brightness"])
        self.yy, self.xx = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
        self.objects = [self._new() for _ in range(self.n_objects)]

    def _new(self) -> dict[str, Any]:
        r = self.rng
        ang = float(r.uniform(0, np.pi))
        return {"kind": "bar" if r.random() < 0.5 else "blob", "x": float(r.uniform(0, self.shape[1])),
                "y": float(r.uniform(0, self.shape[0])), "theta": ang,
                "vx": float(np.cos(ang + np.pi / 2) * self.speed), "vy": float(np.sin(ang + np.pi / 2) * self.speed),
                "life": int(r.integers(20, 80))}

    def step(self) -> np.ndarray:
        frame = np.zeros(self.shape)
        for i, o in enumerate(self.objects):
            o["x"] += o["vx"]
            o["y"] += o["vy"]
            o["life"] -= 1
            if o["life"] <= 0:
                self.objects[i] = o = self._new()
            if o["kind"] == "bar":
                d = (self.xx - o["x"]) * np.cos(o["theta"]) + (self.yy - o["y"]) * np.sin(o["theta"])
                img = (np.abs(d) < self.bar_width / 2).astype(float)
            else:
                img = np.exp(-((self.xx - o["x"]) ** 2 + (self.yy - o["y"]) ** 2) / (2 * self.blob_sigma ** 2))
            frame = np.maximum(frame, img)
        return (self.brightness * frame).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {"objects": [dict(o) for o in self.objects], "rng": rng_state(self.rng)}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.objects = [{k: (str(v) if k == "kind" else (int(v) if k == "life" else float(v)))
                         for k, v in dict(o).items()} for o in s["objects"]]
        set_rng_state(self.rng, s["rng"])
