"""Evaluator: logs per-step outputs and truth summaries, runs probes; never trains anything."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..config import Stage0Config
from ..log import RunLog
from ..seeds import SeedTree
from ..types import STATE_CODE, STATES, AgentOutputs, Truth
from .truth import ContactStats


class MotorStats:
    def __init__(self) -> None:
        self.steps = {s: 0 for s in STATES}
        self.budget = {s: 0.0 for s in STATES}
        self.twitch_onsets = {s: 0 for s in STATES}

    def update(self, out: AgentOutputs) -> None:
        s = out.state
        self.steps[s] += 1
        self.budget[s] += float(out.extras.get("torque_l1", 0.0))
        self.twitch_onsets[s] += int(out.extras.get("twitch_onsets", 0))

    def summary(self, dt_s: float) -> dict[str, Any]:
        total = max(sum(self.steps.values()), 1)
        return {
            "state_share": {s: self.steps[s] / total for s in STATES},
            "torque_budget_per_step": {s: self.budget[s] / max(self.steps[s], 1) for s in STATES},
            "twitch_rate_per_s": {s: self.twitch_onsets[s] / max(self.steps[s], 1) / dt_s for s in STATES},
        }


class Evaluator:
    def __init__(self, cfg: Stage0Config, seeds: SeedTree, log: RunLog):
        self.cfg = cfg
        self.log_ = log
        self.rng = seeds.child("evaluator")
        self.probe_every = int(cfg.p("probes.every"))
        self.contacts = ContactStats()
        self.motor = MotorStats()
        self._last_state: str | None = None
        self.probe_results: list[dict[str, Any]] = []

    def start(self, agent, world, truth: Truth) -> None:
        self.contacts.update(truth)

    def before_step(self, t: int, agent, world) -> None:
        pass

    def log(self, t: int, out: AgentOutputs, truth: Truth) -> None:
        if out.state != self._last_state:
            self.log_.event(t, "state", state=out.state, previous=self._last_state)
            self._last_state = out.state
        self.motor.update(out)
        record = {"state": STATE_CODE[out.state], "age": out.age,
                  "torque_l1": float(out.extras.get("torque_l1", 0.0)),
                  "p_self": out.p_self, "p_unexplained": out.p_unexplained,
                  "p_uncertain": out.p_uncertain, "motor_evidence": out.motor_evidence,
                  "residual": out.residual, "orient": out.orient}
        record.update(self.contacts.update(truth))
        self.log_.step(t, record)

    def probe_due(self, t: int) -> bool:
        return self.probe_every > 0 and t > 0 and (t + 1) % self.probe_every == 0

    def run_probes(self, t: int, agent, world) -> None:
        self.log_.event(t, "probe", name="none")

    def finish(self, agent, world) -> dict[str, Any]:
        return {"steps": self.cfg.total_steps, "environment": self.cfg.environment,
                "contacts": self.contacts.summary(),
                "motor": self.motor.summary(self.cfg.dt_ms / 1000.0),
                "probes": self.probe_results}
