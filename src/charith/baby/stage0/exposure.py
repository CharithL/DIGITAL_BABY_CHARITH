"""Exposure ladder (change log 37): experience segments spaced evenly over 24 -> 40 weeks.

Developmental age a in [0, 1] is gestational week g = 24 + 16 a. A rung is ``segments`` segments of
``segment_steps`` steps; segment k starts at age k / segments. Within a segment the developmental
clock and the maternal clock advance in real time (one step = ``dt_ms``); between segments both
jump. The maternal hour of segment k is (phi + k * 24 / slots) mod 24, with phi uniform per seed.
Probes run after the last segment of each gestational week (16 checkpoints on every rung). On R0
every step is logged; on longer rungs the first ``log_segments_per_week`` segments of each week are
logged step by step and everything else is accumulated online.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import Stage0Config

WEEKS = (24.0, 40.0)
SECONDS_PER_WEEK = 7 * 24 * 3600.0
N_WEEKS = int(WEEKS[1] - WEEKS[0])


def week_of(age: float) -> float:
    return WEEKS[0] + (WEEKS[1] - WEEKS[0]) * age


def age_of(week: float) -> float:
    return (week - WEEKS[0]) / (WEEKS[1] - WEEKS[0])


@dataclass(frozen=True)
class Segment:
    index: int
    t0: int            # global step index of its first step
    steps: int
    age: float         # developmental age at its first step
    hour: float        # maternal clock hour at its first step
    week: int          # gestational week index, 0 (24-25 weeks) .. 15 (39-40 weeks)
    logged: bool       # per-step logs kept for this segment
    probe_after: bool  # the last segment of its gestational week


class ExposurePlan:
    def __init__(self, cfg: Stage0Config, phase_hours: float):
        if cfg.exposure == "legacy":
            raise ValueError("the legacy exposure has no segments")
        P = cfg.p(f"exposure.{cfg.exposure}")
        n, steps, slots = int(P["segments"]), int(P["segment_steps"]), int(P["slots"])
        if n * steps != cfg.total_steps:
            raise ValueError(f"rung {cfg.exposure} has {n} x {steps} = {n * steps} steps, "
                             f"but total_steps is {cfg.total_steps}")
        dt = cfg.dt_ms / 1000.0
        self.rung = cfg.exposure
        self.age_per_step = dt / (SECONDS_PER_WEEK * N_WEEKS)
        self.hour_per_step = dt / 3600.0
        self.phase_hours = float(phase_hours) % 24.0
        log_all = cfg.exposure == "R0"
        per_week_logged = int(cfg.p("exposure.log_segments_per_week"))
        weeks = [min(int(N_WEEKS * k / n + 1e-9), N_WEEKS - 1) for k in range(n)]
        segs, seen = [], {}
        for k in range(n):
            w = weeks[k]
            seen[w] = seen.get(w, 0) + 1
            last_of_week = k == n - 1 or weeks[k + 1] != w
            segs.append(Segment(index=k, t0=k * steps, steps=steps, age=k / n,
                                hour=(self.phase_hours + k * 24.0 / slots) % 24.0, week=w,
                                logged=log_all or seen[w] <= per_week_logged, probe_after=last_of_week))
        self.segments = tuple(segs)
        self.total_steps = n * steps

    def __iter__(self):
        return iter(self.segments)

    def __len__(self) -> int:
        return len(self.segments)
