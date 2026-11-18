"""World facade (S0 stub: a still body in silence and darkness)."""
from __future__ import annotations

import numpy as np

from ..config import Stage0Config
from ..seeds import SeedTree
from ..types import (AUDIO_FRAME, N_PROPRIO, N_TOUCH, VISUAL_SHAPE, MotorCommand, Observation,
                     ReflexWiring, Truth)


class World:
    def __init__(self, cfg: Stage0Config, seeds: SeedTree):
        self.cfg = cfg
        rng = seeds.child("layout")
        self._perm = rng.permutation(N_TOUCH)
        self._region = np.repeat(np.arange(6), 8)[self._perm]
        self.t = 0

    def _emit(self) -> tuple[Observation, Truth]:
        obs = Observation(self.t, np.zeros(N_TOUCH), np.zeros(N_PROPRIO), np.zeros(AUDIO_FRAME),
                          np.zeros(VISUAL_SHAPE))
        truth = Truth(self._region.copy(), np.zeros(N_TOUCH, np.int64))
        return obs, truth

    def reset(self) -> tuple[Observation, Truth]:
        self.t = 0
        return self._emit()

    def step(self, cmd: MotorCommand) -> tuple[Observation, Truth]:
        self.t += 1
        return self._emit()

    def apply_intervention(self, spec) -> None:
        raise NotImplementedError

    def wiring(self) -> ReflexWiring:
        return ReflexWiring(cheek=np.zeros(N_TOUCH, bool))
