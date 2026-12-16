"""Maturation: one clock per sense, three separate dials, and E/I lateral dynamics.

m_s = sigmoid((age - switch_s) / width_s). Each dial (inhibition g_I and tau_I, input gain,
plasticity) follows m_s when its schedule flag is on and is held at its value for ``off_m`` when
the flag is off, so a flag removes only the schedule.

Lateral dynamics: after the feedforward drive d, settle for S steps

    a <- F(gain(m) * d + K_exc a - g_I(m) * i)
    i <- i + (dt / tau_I(m)) * (-i + K_inh a)

with K_exc a narrow and K_inh a broad Gaussian on the sheet and F a rectifier with saturation.
The time-averaged settled activity replaces the fixed Gaussian neighbourhood in the map update,
so maturation changes what is learned, not just a readout.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np

from ..config import Stage0Config

SENSES = ("hearing", "touch", "vision")


def _sheet_d2(rows: int, cols: int) -> np.ndarray:
    yy, xx = np.divmod(np.arange(rows * cols), cols)
    return (yy[:, None] - yy[None, :]) ** 2 + (xx[:, None] - xx[None, :]) ** 2.0


class LateralDynamics:
    def __init__(self, rows: int, cols: int, P: Mapping):
        d2 = _sheet_d2(rows, cols)
        exc, inh = P["exc"], P["inh"]
        self.K_exc = float(exc["weight"]) * np.exp(-d2 / (2.0 * float(exc["sigma"]) ** 2))
        np.fill_diagonal(self.K_exc, 0.0)
        k_inh = np.exp(-d2 / (2.0 * float(inh["sigma"]) ** 2))
        self.K_inh = float(inh["weight"]) * k_inh / k_inh.sum(axis=1, keepdims=True)
        self.steps = int(P["steps"])
        self.dt = float(P["dt"])
        self.sat = float(P["saturation"])
        self.active = float(P["active_threshold"])

    def settle(self, drive: np.ndarray, gain: float, g_I: float, tau_I: float) -> np.ndarray:
        """Activity trace (S, n) for one drive (n,) or a batch: drive (b, n) -> (S, b, n)."""
        a = np.zeros_like(drive)
        i = np.zeros_like(drive)
        trace = np.empty((self.steps,) + drive.shape)
        rate = self.dt / tau_I
        for s in range(self.steps):
            a = np.clip(gain * drive + a @ self.K_exc.T - g_I * i, 0.0, self.sat)
            i = i + rate * (-i + a @ self.K_inh.T)
            trace[s] = a
        return trace

    def regime(self, trace: np.ndarray) -> dict[str, np.ndarray]:
        """Per stimulus: active fraction (peak > threshold), persistence (last / peak total), latency."""
        peak = trace.max(axis=0)
        total = trace.sum(axis=-1)
        peak_total = total.max(axis=0)
        return {"active_fraction": (peak > self.active).mean(axis=-1),
                "persistence": total[-1] / np.maximum(peak_total, 1e-12),
                "latency": total.argmax(axis=0),
                "mean_activity": trace.mean(axis=0)}


class Maturation:
    def __init__(self, cfg: Stage0Config):
        P = cfg.p("maturation")
        self.switch = {s: float(P["switch"][s]) for s in SENSES}
        self.width = {s: float(P["width"][s]) for s in SENSES}
        self.off_m = float(P["off_m"])
        self.schedules = {"inhibition": cfg.inhibition_maturation, "gain": cfg.gain_schedule,
                          "plasticity": cfg.plasticity_schedule}
        self.eta_floor = float(P["plasticity_floor"])
        self.g_I = tuple(float(v) for v in P["inhibition"]["g_I"])
        self.tau_I = tuple(float(v) for v in P["inhibition"]["tau_I"])
        self.gain_range = tuple(float(v) for v in P["gain"])

    def m(self, sense: str, age: float) -> float:
        return float(1.0 / (1.0 + np.exp(-(age - self.switch[sense]) / self.width[sense])))

    def dial_m(self, dial: str, sense: str, age: float) -> float:
        return self.m(sense, age) if self.schedules[dial] else self.off_m

    @staticmethod
    def _lerp(pair: tuple[float, float], m: float) -> float:
        return pair[0] + (pair[1] - pair[0]) * m

    def plasticity(self, sense: str, age: float) -> float:
        """Learning-rate scale in [floor, 1]: 1 when immature, the floor when mature."""
        m = self.dial_m("plasticity", sense, age)
        return self.eta_floor + (1.0 - self.eta_floor) * (1.0 - m)

    def inhibition(self, sense: str, age: float) -> tuple[float, float]:
        m = self.dial_m("inhibition", sense, age)
        return self._lerp(self.g_I, m), self._lerp(self.tau_I, m)

    def gain(self, sense: str, age: float) -> float:
        return self._lerp(self.gain_range, self.dial_m("gain", sense, age))
