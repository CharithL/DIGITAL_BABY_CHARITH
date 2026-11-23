"""Body-side front ends: causal normalisation (hearing filterbank and visual patches added later).

``ModalityNorm`` centres each channel by its running (causal) mean and divides the whole
modality by one pooled running variance, so a rarely-touched receptor keeps its true relative
scale instead of being inflated by its own tiny variance.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from numpy.core.umath import clip as _clip      # the ufunc np.clip calls, without the wrapper

from ..config import Stage0Config
from ..types import N_PROPRIO, N_TOUCH


class ModalityNorm:
    def __init__(self, n: int, tau: float, var_floor: float):
        self.mean = np.zeros(n)
        self.var = np.zeros(n)
        self.count = 0
        self.alpha = 1.0 / float(tau)
        self.floor = float(var_floor)

    def pooled_var(self) -> float:
        return float(np.add.reduce(self.var) / self.var.size)      # == float(self.var.mean())

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / np.sqrt(max(self.pooled_var(), self.floor))

    def update(self, x: np.ndarray) -> None:
        a = max(self.alpha, 1.0 / (self.count + 1))
        d = x - self.mean
        self.mean += a * d
        self.var = (1.0 - a) * (self.var + a * d * d)
        self.count += 1

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": self.count}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.mean = np.array(s["mean"], float)
        self.var = np.array(s["var"], float)
        self.count = int(s["count"])


class BodySense:
    """Touch (48) + proprioception (16) -> normalised sensory vector ``z`` (64).

    ``z`` is what the forward model predicts; the body map sees ``scale * z``, where the fixed
    per-modality scale (weight / sqrt(channels)) stops 48 touch channels swamping 16 position ones.
    """

    def __init__(self, cfg: Stage0Config):
        P = cfg.p("body_sense")
        self.touch = ModalityNorm(N_TOUCH, P["norm_tau"], P["var_floor"]["touch"])
        self.proprio = ModalityNorm(N_PROPRIO, P["norm_tau"], P["var_floor"]["proprio"])
        self.clip = float(P["clip"])
        self.scale = np.concatenate([
            np.full(N_TOUCH, float(P["touch_weight"]) / np.sqrt(N_TOUCH)),
            np.full(N_PROPRIO, float(P["proprio_weight"]) / np.sqrt(N_PROPRIO))])

    def transform(self, touch: np.ndarray, proprio: np.ndarray) -> np.ndarray:
        z = np.concatenate([self.touch.transform(touch), self.proprio.transform(proprio)])
        return _clip(z, -self.clip, self.clip)

    def transform_batch(self, touch: np.ndarray, proprio: np.ndarray) -> np.ndarray:
        zt = (touch - self.touch.mean) / np.sqrt(max(self.touch.pooled_var(), self.touch.floor))
        zp = (proprio - self.proprio.mean) / np.sqrt(max(self.proprio.pooled_var(), self.proprio.floor))
        zp = np.broadcast_to(zp, (len(zt), N_PROPRIO))
        return np.clip(np.concatenate([zt, zp], axis=1), -self.clip, self.clip)

    def update(self, touch: np.ndarray, proprio: np.ndarray) -> None:
        self.touch.update(touch)
        self.proprio.update(proprio)

    def state_dict(self) -> dict[str, Any]:
        return {"touch": self.touch.state_dict(), "proprio": self.proprio.state_dict()}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.touch.load_state_dict(s["touch"])
        self.proprio.load_state_dict(s["proprio"])
