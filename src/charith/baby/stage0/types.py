"""Interfaces shared by the world, the agent and the evaluator (guide Appendix C).

``Truth`` is defined here so the world and the evaluator can share it; the learner and the
agent's body-side modules never import or mention it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

N_TOUCH = 48
N_JOINTS = 8
N_PROPRIO = 2 * N_JOINTS
N_SENSE = N_TOUCH + N_PROPRIO
AUDIO_RATE = 16_000
AUDIO_FRAME = 320
VISUAL_SHAPE = (16, 16)
STATES = ("active_sleep", "quiet_rest", "wake_like")
STATE_CODE = {s: i for i, s in enumerate(STATES)}
REGIONS = ("head", "torso", "left_arm", "right_arm", "left_leg", "right_leg")
CONTACT_SOURCES = ("none", "wall", "self", "external")


def frozen_array(value: Any, shape: tuple[int, ...], dtype: Any = np.float32) -> np.ndarray:
    arr = np.array(value, dtype=dtype, copy=True)
    if arr.shape != shape:
        raise ValueError(f"expected shape {shape}, got {arr.shape}")
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class Observation:
    t: int
    touch: np.ndarray      # (48,) float32 in [0, 1]; receptor order permuted per seed
    proprio: np.ndarray    # (16,) float32: 8 angles + 8 velocities, noisy, 1-step delay
    audio: np.ndarray      # (320,) float32: this step's waveform after the womb filter
    visual: np.ndarray     # (16, 16) float32: what reaches the eyes from outside

    def __post_init__(self) -> None:
        object.__setattr__(self, "touch", frozen_array(self.touch, (N_TOUCH,)))
        object.__setattr__(self, "proprio", frozen_array(self.proprio, (N_PROPRIO,)))
        object.__setattr__(self, "audio", frozen_array(self.audio, (AUDIO_FRAME,)))
        object.__setattr__(self, "visual", frozen_array(self.visual, VISUAL_SHAPE))


@dataclass(frozen=True)
class MotorCommand:
    torque: np.ndarray     # (8,) float32 in [-1, 1]

    def __post_init__(self) -> None:
        arr = frozen_array(self.torque, (N_JOINTS,))
        if np.any(np.abs(arr) > 1.0 + 1e-6) or not np.all(np.isfinite(arr)):
            raise ValueError("motor command must be finite and within [-1, 1]")
        object.__setattr__(self, "torque", arr)

    @staticmethod
    def zero() -> "MotorCommand":
        return MotorCommand(np.zeros(N_JOINTS, np.float32))


@dataclass(frozen=True)
class Truth:               # world/ and evaluator/ only
    receptor_region: np.ndarray   # (48,) int, 0-5, in observation channel order
    contact_source: np.ndarray    # (48,) int: 0 none, 1 wall, 2 self, 3 external
    intervention: str | None = None
    audio_meta: Mapping[str, Any] = field(default_factory=dict)  # speaker, language, utterance, transcript
    phase: str = "prenatal"       # prenatal | transition | postnatal
    extra: Mapping[str, Any] = field(default_factory=dict)       # joint state, executed torque, ...


@dataclass(frozen=True)
class ReflexWiring:
    """Innate wiring of the body (not learned, not Truth).

    ``cheek`` marks the touch channels the rooting reflex arc is anatomically wired to. Only
    the orienting readout uses it; no learner receives it.

    ``skin_positions`` are the receptors' positions on the skin in a fixed reference posture
    (observation channel order), a bias the guide allows ("receptor positions"). Only the skin
    wave generator of ``touch_protomap`` uses them. There are deliberately no segment or region
    ids here: the learner still sees anonymous channels.
    """
    cheek: np.ndarray  # (48,) bool, observation channel order
    skin_positions: np.ndarray | None = None   # (48, 2) float, observation channel order


@dataclass(frozen=True)
class AgentOutputs:
    p_self: float = 0.0
    p_unexplained: float = 0.0
    p_uncertain: float = 1.0
    motor_evidence: float = 0.0
    body_map_activity: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    sound_map_activity: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    familiarity: Mapping[str, float] = field(default_factory=dict)
    orient: float = 0.0
    residual: float = 0.0
    surprise: float = 0.0
    state: str = "active_sleep"
    age: float = 0.0
    extras: Mapping[str, Any] = field(default_factory=dict)
