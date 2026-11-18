"""Evaluator (S0 stub): logs per-step outputs and truth summaries; never trains."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..config import Stage0Config
from ..log import RunLog
from ..seeds import SeedTree
from ..types import STATE_CODE, AgentOutputs, Truth


class Evaluator:
    def __init__(self, cfg: Stage0Config, seeds: SeedTree, log: RunLog):
        self.cfg = cfg
        self.log_ = log
        self.probe_every = int(cfg.p("probes.every"))
        self._last_state: str | None = None
        self._n_contact_steps = 0

    def start(self, agent, world, truth: Truth) -> None:
        pass

    def before_step(self, t: int, agent, world) -> None:
        pass

    def log(self, t: int, out: AgentOutputs, truth: Truth) -> None:
        if out.state != self._last_state:
            self.log_.event(t, "state", state=out.state, previous=self._last_state)
            self._last_state = out.state
        n_contact = int(np.count_nonzero(truth.contact_source))
        self._n_contact_steps += n_contact > 0
        self.log_.step(t, {
            "state": STATE_CODE[out.state], "age": out.age, "p_self": out.p_self,
            "p_unexplained": out.p_unexplained, "p_uncertain": out.p_uncertain,
            "motor_evidence": out.motor_evidence, "orient": out.orient, "n_contact": n_contact,
        })

    def probe_due(self, t: int) -> bool:
        return self.probe_every > 0 and t > 0 and t % self.probe_every == 0

    def run_probes(self, t: int, agent, world) -> None:
        self.log_.event(t, "probe", name="none")

    def finish(self, agent, world) -> dict[str, Any]:
        return {"steps": self.cfg.total_steps, "contact_steps": self._n_contact_steps}
