"""Stage0Agent (S2: real clock and motor generator; learners still stubbed)."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import numpy as np

from ..agent.clock import Clock
from ..agent.motor import MotorGenerator
from ..config import Stage0Config
from ..seeds import SeedTree
from ..types import AgentOutputs, MotorCommand, Observation, ReflexWiring, STATES


class Stage0Agent:
    def __init__(self, cfg: Stage0Config, seeds: SeedTree, wiring: ReflexWiring | None = None):
        self.cfg = cfg
        self.clock = Clock(cfg, seeds.child("clock"))
        self.motor = MotorGenerator(cfg, seeds.subtree("motor"))
        self.efference = np.zeros(8, np.float32)
        self.state, self.age = STATES[0], 0.0
        self._frozen = False
        self._n_observed = 0

    def act(self, state: str, age: float) -> MotorCommand:
        self.state, self.age = state, age
        self.efference = self.motor.step(state, age)
        return MotorCommand(self.efference)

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
        return AgentOutputs(state=self.state, age=self.age,
                            extras={"torque_l1": float(np.abs(self.efference).sum()),
                                    "twitch_onsets": self.motor.last_onsets})

    @contextmanager
    def frozen(self) -> Iterator["Stage0Agent"]:
        previous, self._frozen = self._frozen, True
        try:
            yield self
        finally:
            self._frozen = previous
