"""Developmental clocks: age in [0, 1] and a semi-Markov sleep/wake schedule.

``Clock`` (schedule v1, the S2 clock): active sleep alternates with either quiet rest or wake-like
episodes. Given target time shares and the mean durations of quiet rest and wake-like episodes,
the branch probability and the active-sleep mean duration are derived so the long-run shares
match the targets. The quiet/wake branch uses error diffusion (a low-discrepancy sequence with a
random phase), so shares hold over short runs too; episode durations stay gamma-distributed.
The schedule is an assumption, not fetal sleep staging.

``WombClock`` (schedule realistic, change log 35): before 32 weeks activity (state
``active_sleep``) and quiescence (``quiet_rest``) alternate, mean episodes 42 and 58 min; from 32
weeks active sleep (60 min) is followed by quiet sleep (45 min) or, with probability w, a
wake-like episode (30 min). With ``maternal_day`` w is 0.83 at night and 0.083 by day, else 1/3.

On the exposure ladder (entry 37) both clocks advance age and the maternal hour in real time
within a segment; ``begin_segment`` jumps them and redraws the state from its stationary
distribution at the new age and hour (a golden-ratio low-discrepancy sequence through the state
shares, with a length-biased residual duration), so shares hold over a few segments.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..config import Stage0Config
from ..seeds import rng_state, set_rng_state
from ..types import STATES

AS, QR, WL = STATES
GOLDEN = 0.6180339887498949


def _in_day(hour: float, day: tuple[float, float]) -> bool:
    return day[0] <= hour % 24.0 < day[1]


class _Segmented:
    """Age and maternal hour: legacy (age = t / total) or real time within ladder segments."""

    def _init_time(self, cfg: Stage0Config) -> None:
        self.total = cfg.total_steps
        self.ladder = cfg.exposure != "legacy"
        dt = cfg.dt_ms / 1000.0
        self.age_rate = dt / (7 * 24 * 3600.0 * 16)
        self.hour_rate = dt / 3600.0
        self.seg_t0, self.seg_age, self.seg_hour = 0, 0.0, 0.0
        self.segments_begun = 0

    def age(self, t: int) -> float:
        if not self.ladder:
            return t / self.total
        return self.seg_age + (t - self.seg_t0) * self.age_rate

    def hour(self, t: int) -> float:
        return (self.seg_hour + (t - self.seg_t0) * self.hour_rate) % 24.0

    def _set_segment(self, t0: int, age: float, hour: float) -> float:
        self.seg_t0, self.seg_age, self.seg_hour = int(t0), float(age), float(hour) % 24.0
        u = (self.redraw_phase + self.segments_begun * GOLDEN) % 1.0
        self.segments_begun += 1
        return u

    def _redraw(self, u: float, shares: dict[str, float], mean: dict[str, float]) -> None:
        """State from the stationary shares (CDF at u); remaining time length-biased residual."""
        acc = 0.0
        state = next(iter(shares))
        for s, p in shares.items():
            acc += p
            if u < acc:
                state = s
                break
        mu = mean[state]
        total = self.rng.gamma(self.shape + 1.0, mu / self.shape)     # length-biased episode length
        self.state = state
        self.remaining = max(1, int(round(self.rng.random() * total)))
        self.t_last = self.seg_t0 - 1

    def weeks_at(self, age: float) -> float:
        """Gestational week of a developmental age (age 0 -> 24 weeks, 1 -> 40 weeks)."""
        return self.weeks[0] + age * (self.weeks[1] - self.weeks[0])

    def _time_state(self) -> dict[str, Any]:
        return {"seg_t0": self.seg_t0, "seg_age": self.seg_age, "seg_hour": self.seg_hour,
                "segments_begun": self.segments_begun}

    def _load_time_state(self, s: Mapping[str, Any]) -> None:
        if "seg_t0" in s:
            self.seg_t0, self.seg_age = int(s["seg_t0"]), float(s["seg_age"])
            self.seg_hour, self.segments_begun = float(s["seg_hour"]), int(s["segments_begun"])


class Clock(_Segmented):
    def __init__(self, cfg: Stage0Config, rng: np.random.Generator):
        P = cfg.p("clock")
        self._init_time(cfg)
        s = {k: float(v) for k, v in P["shares"].items()}
        self.shares = {AS: s[AS], QR: s[QR], WL: s[WL]}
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
        self.redraw_phase = 0.0                     # drawn at the first segment (ladder only)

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

    def begin_segment(self, t0: int, age: float, hour: float) -> None:
        if self.segments_begun == 0:
            self.redraw_phase = float(self.rng.random())
        u = self._set_segment(t0, age, hour)
        self._redraw(u, self.shares, self.mean)

    def state_dict(self) -> dict[str, Any]:
        s = {"state": self.state, "remaining": self.remaining, "t_last": self.t_last,
             "branch_acc": self.branch_acc, "rng": rng_state(self.rng)}
        if self.ladder:
            s.update(self._time_state(), redraw_phase=self.redraw_phase)
        return s

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.branch_acc = float(s["branch_acc"])
        self.state = str(s["state"])
        self.remaining = int(s["remaining"])
        self.t_last = int(s["t_last"])
        set_rng_state(self.rng, s["rng"])
        if self.ladder:
            self._load_time_state(s)
            self.redraw_phase = float(s["redraw_phase"])


class WombClock(_Segmented):
    def __init__(self, cfg: Stage0Config, rng: np.random.Generator):
        P = cfg.p("womb_clock")
        self._init_time(cfg)
        per_min = 60.0 / (cfg.dt_ms / 1000.0)
        self.switch_age = (float(P["switch_week"]) - 24.0) / 16.0
        self.early = {AS: float(P["early"][AS]) * per_min, QR: float(P["early"][QR]) * per_min}
        self.late = {s: float(P["late"][s]) * per_min for s in STATES}
        self.shape = float(P["duration_shape"])
        self.maternal = cfg.maternal_day
        self.w_base = float(P["wake_probability"])
        if self.maternal:
            M = cfg.p("maternal")
            self.w_night, self.w_day = float(M["wake_probability_night"]), float(M["wake_probability_day"])
            self.day = tuple(float(h) for h in M["day_hours"])
        self.weeks = (24.0, 40.0)
        self.rng = rng
        self.branch_acc = float(rng.random())
        self.redraw_phase = float(rng.random())
        self.state = AS
        self.remaining = self._duration(AS, 0.0)
        self.t_last = -1
        self.episodes: dict[str, list[float]] = {}   # fresh episodes: "regime/state" -> [n, total steps]

    def regime(self, age: float) -> str:
        return "early" if age < self.switch_age else "late"

    def wake_probability(self, hour: float) -> float:
        if not self.maternal:
            return self.w_base
        return self.w_day if _in_day(hour, self.day) else self.w_night

    def means(self, age: float) -> dict[str, float]:
        return self.early if self.regime(age) == "early" else self.late

    def shares(self, age: float, hour: float) -> dict[str, float]:
        """Stationary state shares at this age and hour."""
        if self.regime(age) == "early":
            tot = self.early[AS] + self.early[QR]
            return {AS: self.early[AS] / tot, QR: self.early[QR] / tot, WL: 0.0}
        w = self.wake_probability(hour)
        parts = {AS: self.late[AS], QR: (1.0 - w) * self.late[QR], WL: w * self.late[WL]}
        tot = sum(parts.values())
        return {s: v / tot for s, v in parts.items()}

    def _duration(self, state: str, age: float) -> int:
        mu = self.means(age)[state]
        return max(1, int(round(self.rng.gamma(self.shape, mu / self.shape))))

    def tick(self, t: int) -> tuple[str, float]:
        age = self.age(t)
        if t != self.t_last:
            if self.remaining <= 0:
                regime = self.regime(age)
                if self.state != AS:
                    self.state = AS
                elif regime == "early":
                    self.state = QR
                else:
                    self.branch_acc += self.wake_probability(self.hour(t))
                    wake = self.branch_acc >= 1.0
                    self.branch_acc -= wake
                    self.state = WL if wake else QR
                self.remaining = self._duration(self.state, age)
                key = f"{regime}/{self.state}"
                n, tot = self.episodes.get(key, [0, 0.0])
                self.episodes[key] = [n + 1, tot + self.remaining]
            self.remaining -= 1
            self.t_last = t
        return self.state, age

    def begin_segment(self, t0: int, age: float, hour: float) -> None:
        u = self._set_segment(t0, age, hour)
        self._redraw(u, self.shares(age, hour), self.means(age))

    def state_dict(self) -> dict[str, Any]:
        return {"state": self.state, "remaining": self.remaining, "t_last": self.t_last,
                "branch_acc": self.branch_acc, "redraw_phase": self.redraw_phase,
                "episodes": {k: list(v) for k, v in self.episodes.items()},
                "rng": rng_state(self.rng), **self._time_state()}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.state = str(s["state"])
        self.remaining = int(s["remaining"])
        self.t_last = int(s["t_last"])
        self.branch_acc = float(s["branch_acc"])
        self.redraw_phase = float(s["redraw_phase"])
        self.episodes = {k: [float(x) for x in v] for k, v in dict(s["episodes"]).items()}
        set_rng_state(self.rng, s["rng"])
        self._load_time_state(s)


def make_clock(cfg: Stage0Config, rng: np.random.Generator):
    return WombClock(cfg, rng) if cfg.schedule == "realistic" else Clock(cfg, rng)
