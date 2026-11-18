"""Developmental clock: age in [0, 1] and a semi-Markov sleep/wake schedule.

The schedule is an assumption, not fetal sleep staging. Active sleep alternates with either
quiet rest or wake-like episodes. Given target time shares and the mean durations of quiet rest
and wake-like episodes, the branch probability and the active-sleep mean duration are derived
so the long-run shares match the targets. The quiet/wake branch uses error diffusion (a
low-discrepancy sequence with a random phase), so shares hold over short runs too; episode
durations stay gamma-distributed.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..config import Stage0Config
from ..seeds import rng_state, set_rng_state
from ..types import STATES

AS, QR, WL = STATES


class Clock:
    def __init__(self, cfg: Stage0Config, rng: np.random.Generator):
        P = cfg.p("clock")
        self.total = cfg.total_steps
        s = {k: float(v) for k, v in P["shares"].items()}
        mu_q, mu_w = float(P["mean_steps"]["quiet_rest"]), float(P["mean_steps"]["wake_like"])
        self.p_quiet = s[QR] * mu_w / (s[QR] * mu_w + s[WL] * mu_q)
        mu_a = s[AS] / (1.0 - s[AS]) * (self.p_quiet * mu_q + (1.0 - self.p_quiet) * mu_w)
        self.mean = {AS: mu_a, QR: mu_q, WL: mu_w}
        self.shape = float(P["duration_shape"])
        self.weeks = tuple(float(w) for w in P["gestational_weeks"])
        self.rng = rng
        self.branch_acc = float(rng.random())
        self.state = AS
        self.remaining = self._duration(AS)
        self.t_last = -1

    def _duration(self, state: str) -> int:
        return max(1, int(round(self.rng.gamma(self.shape, self.mean[state] / self.shape))))

    def tick(self, t: int) -> tuple[str, float]:
        if t != self.t_last:
            if self.remaining <= 0:
                if self.state == AS:
                    self.branch_acc += self.p_quiet
                    quiet = self.branch_acc >= 1.0
                    self.branch_acc -= quiet
                    self.state = QR if quiet else WL
                else:
                    self.state = AS
                self.remaining = self._duration(self.state)
            self.remaining -= 1
            self.t_last = t
        return self.state, self.age(t)

    def age(self, t: int) -> float:
        return t / self.total

    def weeks_at(self, age: float) -> float:
        """Declared reporting convention (age 0 -> 24 weeks, 1 -> 40 weeks), not a calibration."""
        return self.weeks[0] + age * (self.weeks[1] - self.weeks[0])

    def state_dict(self) -> dict[str, Any]:
        return {"state": self.state, "remaining": self.remaining, "t_last": self.t_last,
                "branch_acc": self.branch_acc, "rng": rng_state(self.rng)}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.branch_acc = float(s["branch_acc"])
        self.state = str(s["state"])
        self.remaining = int(s["remaining"])
        self.t_last = int(s["t_last"])
        set_rng_state(self.rng, s["rng"])
