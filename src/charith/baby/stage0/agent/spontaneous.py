"""Spontaneous waves: retinal-like waves for the visual pathway (S7) and skin waves for touch.

``SkinWaves`` (``touch_protomap``; review section 2): in mice a coarse body map forms from
spontaneous thalamic waves before any sensory input (Anton-Bolanos et al. 2019). A wave starts
at a random receptor and spreads by distance along the skin in a fixed reference posture. The
generator is built from receptor skin positions only (a bias); it never receives segment or
region ids, and the learner still sees anonymous channels.

Internal (retinal-like) waves: a 16 x 16 excitable sheet in the visual pathway only.

Cells are at rest, active (``active_steps``) or refractory (``refractory_steps``). Sparse random
nucleation; a resting cell activates with probability ``propagation`` when at least ``threshold``
of its 8 neighbours are active; then it recovers. With ``wave_direction_bias`` the neighbours on
the -x side count extra, so waves flow forward (+x).

``wave_structure`` controls what reaches the retina (the real sheet always runs as a shadow):
* real             the wave frame;
* noise            the same number of active pixels, placed independently (matched energy);
* spatial_shuffle  the wave frame under a fixed random pixel permutation;
* temporal_shuffle a random frame from the last ``shuffle_buffer`` wave frames.
``waves=False`` sends nothing. External light suppresses spontaneous activity, so at birth the
retina switches from waves to scenes without any signal reaching the agent.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Mapping

import numpy as np
from scipy.signal import convolve2d

from ..config import Stage0Config
from ..seeds import rng_state, set_rng_state


class SkinWaves:
    """Travelling fronts over the skin: receptor i is active while the front, a ring of radius
    ``speed x tau`` around the wave's origin, passes its distance from the origin.

        a_i(tau) = amplitude * exp(-(d_io - speed * tau)^2 / (2 width^2))   (zero below ``cutoff``)

    A wave dies once the front passes ``max_radius``; a silent gap (``gap`` steps) follows.
    Distances are Euclidean in the reference posture, where the limbs are extended, so they
    approximate distance along the skin."""

    def __init__(self, positions: np.ndarray, P: Mapping[str, Any], rng: np.random.Generator):
        pos = np.asarray(positions, float)
        if pos.ndim != 2 or pos.shape[1] != 2:
            raise ValueError("SkinWaves takes (n, 2) receptor positions and nothing else")
        self.d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
        self.n = len(pos)
        self.speed = float(P["speed"])
        self.width = float(P["width"])
        self.max_radius = float(P["max_radius"])
        self.gap = tuple(int(v) for v in P["gap"])
        self.amplitude = float(P["amplitude"])
        self.cutoff = float(P["cutoff"])
        self.rng = rng
        self.origin = -1
        self.tau = 0
        self.wait = self._gap()
        self.waves = 0

    def _gap(self) -> int:
        return int(self.rng.integers(self.gap[0], self.gap[1] + 1))

    def step(self, rate: float = 1.0) -> np.ndarray:
        """Activity (n,) of the receptors at this step, in [0, amplitude].

        ``rate`` scales how often waves start: when a silent gap ends, a wave starts with
        probability ``rate`` and otherwise another gap follows (no draw is made at rate 1)."""
        if self.origin < 0:
            if self.wait > 0:
                self.wait -= 1
                return np.zeros(self.n)
            if rate < 1.0 and self.rng.random() >= rate:
                self.wait = self._gap()
                return np.zeros(self.n)
            self.origin = int(self.rng.integers(self.n))
            self.tau = 0
            self.waves += 1
        r = self.speed * self.tau
        a = self.amplitude * np.exp(-(self.d[self.origin] - r) ** 2 / (2.0 * self.width ** 2))
        a[a < self.cutoff] = 0.0
        self.tau += 1
        if r >= self.max_radius:
            self.origin = -1
            self.wait = self._gap()
        return a

    def state_dict(self) -> dict[str, Any]:
        return {"origin": self.origin, "tau": self.tau, "wait": self.wait, "waves": self.waves,
                "rng": rng_state(self.rng)}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.origin, self.tau, self.wait, self.waves = (int(s[k]) for k in ("origin", "tau", "wait", "waves"))
        set_rng_state(self.rng, s["rng"])


class RetinalWaves:
    def __init__(self, cfg: Stage0Config, rng: np.random.Generator):
        P = cfg.p("waves")
        self.shape = tuple(int(v) for v in P["sheet"])
        self.enabled = cfg.waves
        self.structure = cfg.wave_structure
        self.p_nuc = float(P["nucleation"])
        self.threshold = float(P["threshold"])
        self.p_prop = float(P["propagation"])
        self.active_steps = int(P["active_steps"])
        self.refr_steps = int(P["refractory_steps"])
        self.light_k = float(P["light_suppression"])
        k = np.ones((3, 3))
        k[1, 1] = 0.0
        if cfg.wave_direction_bias:
            k[:, 0] += float(P["direction_bias"])      # the -x column pushes waves towards +x
        self.kernel = k
        self.rng = rng
        n = self.shape[0] * self.shape[1]
        self.perm = rng.permutation(n)
        self.timer = np.zeros(self.shape, np.int64)    # 0 rest; 1..A active; A+1..A+R refractory
        self.buffer: deque[np.ndarray] = deque(maxlen=int(P["shuffle_buffer"]))
        self.frames = 0

    def _advance(self) -> np.ndarray:
        active = (self.timer >= 1) & (self.timer <= self.active_steps)
        drive = convolve2d(active.astype(float), self.kernel, mode="same", boundary="fill")
        rest = self.timer == 0
        r = self.rng.random(self.shape)
        fire = rest & (((drive >= self.threshold) & (r < self.p_prop)) | (self.rng.random(self.shape) < self.p_nuc))
        self.timer = np.where(self.timer > 0, self.timer + 1, 0)
        self.timer[self.timer > self.active_steps + self.refr_steps] = 0
        self.timer[fire] = 1
        return ((self.timer >= 1) & (self.timer <= self.active_steps)).astype(np.float32)

    def step(self) -> np.ndarray:
        real = self._advance()
        self.frames += 1
        self.buffer.append(real)
        if not self.enabled:
            return np.zeros(self.shape, np.float32)
        if self.structure == "real":
            return real
        if self.structure == "noise":
            out = np.zeros(real.size, np.float32)
            out[self.rng.choice(real.size, size=int(real.sum()), replace=False)] = 1.0
            return out.reshape(self.shape)
        if self.structure == "spatial_shuffle":
            return real.ravel()[self.perm].reshape(self.shape)
        return self.buffer[int(self.rng.integers(len(self.buffer)))]

    def retina(self, waves: np.ndarray, light: np.ndarray) -> np.ndarray:
        """What the visual map sees: external light plus spontaneous waves that light suppresses."""
        level = float(np.clip(self.light_k * float(np.mean(light)), 0.0, 1.0))
        return np.clip(light + (1.0 - level) * waves, 0.0, 1.0)

    def state_dict(self) -> dict[str, Any]:
        return {"timer": self.timer.copy(), "buffer": [f.copy() for f in self.buffer],
                "frames": self.frames, "rng": rng_state(self.rng)}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.timer = np.array(s["timer"], np.int64)
        self.buffer.clear()
        self.buffer.extend(np.array(f, np.float32) for f in s["buffer"])
        self.frames = int(s["frames"])
        set_rng_state(self.rng, s["rng"])
