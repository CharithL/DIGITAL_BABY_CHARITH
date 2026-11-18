"""Stage0Agent (S0 stub: a silent agent with stubbed learners)."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import numpy as np

from ..config import Stage0Config
from ..seeds import SeedTree
from ..types import STATES, AgentOutputs, MotorCommand, Observation, ReflexWiring


class _StubClock:
    def __init__(self, cfg: Stage0Config):
        self.total = cfg.total_steps

    def tick(self, t: int) -> tuple[str, float]:
        return STATES[0], t / self.total


class Stage0Agent:
    def __init__(self, cfg: Stage0Config, seeds: SeedTree, wiring: ReflexWiring | None = None):
        self.cfg = cfg
        self.clock = _StubClock(cfg)
        self._frozen = False
        self._outputs = AgentOutputs()
        self._n_observed = 0

    def act(self, state: str, age: float) -> MotorCommand:
        return MotorCommand.zero()

    def cache_predictions(self, cmd: MotorCommand) -> None:
        pass

    def observe(self, obs: Observation) -> None:
        if not isinstance(obs, Observation):
            raise TypeError("Stage0Agent.observe accepts only an Observation")
        if not self._frozen:
            self._n_observed += 1

    def replay_own_sequences(self) -> None:
        pass

    def outputs(self) -> AgentOutputs:
        return self._outputs

    @contextmanager
    def frozen(self) -> Iterator["Stage0Agent"]:
        previous, self._frozen = self._frozen, True
        try:
            yield self
        finally:
            self._frozen = previous

    def state_dict(self) -> dict[str, np.ndarray]:
        return {"n_observed": np.array(self._n_observed)}
