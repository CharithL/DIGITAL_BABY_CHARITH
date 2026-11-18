"""Motor generator: fetal-like movement and its efference copy.

* active sleep: sparse, weak impulses of 1-3 steps, usually one joint, with per-joint refractory
  periods, a global gap, and occasional coordinated bouts;
* wake-like: longer, smoother, multi-joint movement (episodes of smoothed noise shared within a limb);
* quiet rest: near silence (rare, very weak impulses).

``twitches=False`` keeps the twitch process running as a shadow and replaces its output with
continuous low-amplitude movement paid from a per-state budget account, so the total |torque|
per state matches the twitch budget. ``weak_early_muscle`` scales the command with age.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..config import Stage0Config
from ..seeds import SeedTree, rng_state, set_rng_state
from ..types import N_JOINTS, STATES

LIMB_OF_JOINT = np.repeat(np.arange(4), 2)


class MotorGenerator:
    def __init__(self, cfg: Stage0Config, seeds: SeedTree):
        P = cfg.p("motor")
        self.twitches = cfg.twitches
        self.weak_early_muscle = cfg.weak_early_muscle
        self.muscle_start = float(P["muscle_start"])
        tw = P["twitch"]
        self.rate = {s: float(tw["rate"][s]) for s in STATES}
        self.amp = {s: tuple(float(a) for a in tw["amplitude"][s]) for s in STATES}
        self.dur_p = np.array(tw["duration_probs"], float)
        self.joint_refr = tuple(int(x) for x in tw["joint_refractory"])
        self.gap = tuple(int(x) for x in tw["global_gap"])
        self.bout_rate = float(tw["bout_rate"])
        self.bout_size = tuple(int(x) for x in tw["bout_size"])
        wk = P["wake"]
        self.wake_amp = float(wk["amplitude"])
        self.wake_alpha = 1.0 / float(wk["tau_steps"])
        self.wake_shared = float(wk["shared_fraction"])
        self.wake_on, self.wake_off = float(wk["episode_steps"]), float(wk["pause_steps"])
        ct = P["continuous"]
        self.pace = float(ct["pace"])
        self.cont_alpha = 1.0 / float(ct["tau_steps"])
        self.rng_twitch = seeds.child("twitch")
        self.rng_wake = seeds.child("wake")
        self.rng_cont = seeds.child("continuous")
        self.imp_left = np.zeros(N_JOINTS, int)
        self.imp_amp = np.zeros(N_JOINTS)
        self.refr = np.zeros(N_JOINTS, int)
        self.gap_left = 0
        self.wake_x = np.zeros(N_JOINTS)
        self.wake_shared_x = np.zeros(4)
        self.wake_moving = False
        self.wake_left = 0
        self.cont_dir = np.zeros(N_JOINTS)
        self.owed = {s: 0.0 for s in STATES}
        self.silent_left = 0
        self.last_twitch = np.zeros(N_JOINTS)
        self.last_onsets = 0

    # components -------------------------------------------------------------------------
    def _twitch(self, state: str) -> np.ndarray:
        rng = self.rng_twitch
        self.refr = np.maximum(self.refr - 1, 0)
        self.gap_left = max(self.gap_left - 1, 0)
        onsets = 0
        if self.gap_left == 0 and self.rate[state] > 0:
            free = np.flatnonzero((self.refr == 0) & (self.imp_left == 0))
            bout = state == STATES[0] and rng.random() < self.bout_rate
            if free.size and (bout or rng.random() < self.rate[state]):
                k = min(free.size, int(rng.integers(self.bout_size[0], self.bout_size[1] + 1))) if bout else 1
                joints = rng.choice(free, size=k, replace=False)
                lo, hi = self.amp[state]
                dur = int(rng.choice(3, p=self.dur_p)) + 1
                self.imp_amp[joints] = rng.uniform(lo, hi, k) * rng.choice((-1.0, 1.0), k)
                self.imp_left[joints] = dur
                self.refr[joints] = dur + rng.integers(self.joint_refr[0], self.joint_refr[1] + 1, k)
                self.gap_left = dur + int(rng.integers(self.gap[0], self.gap[1] + 1))
                onsets = k
        out = np.where(self.imp_left > 0, self.imp_amp, 0.0)
        self.imp_left = np.maximum(self.imp_left - 1, 0)
        self.last_onsets = onsets
        return out

    def _wake(self, state: str) -> np.ndarray:
        rng = self.rng_wake
        noise = rng.normal(size=N_JOINTS)
        shared = rng.normal(size=4)
        a = self.wake_alpha
        self.wake_x += a * (noise * np.sqrt(2.0 / a) - self.wake_x)
        self.wake_shared_x += a * (shared * np.sqrt(2.0 / a) - self.wake_shared_x)
        if state != STATES[2]:
            self.wake_moving, self.wake_left = False, 0
            return np.zeros(N_JOINTS)
        if self.wake_left <= 0:
            self.wake_moving = not self.wake_moving
            mean = self.wake_on if self.wake_moving else self.wake_off
            self.wake_left = max(1, int(rng.exponential(mean)))
        self.wake_left -= 1
        if not self.wake_moving:
            return np.zeros(N_JOINTS)
        mix = self.wake_shared * self.wake_shared_x[LIMB_OF_JOINT] + (1.0 - self.wake_shared) * self.wake_x
        return self.wake_amp * mix

    def _continuous(self, state: str, budget: float) -> np.ndarray:
        rng = self.rng_cont
        self.cont_dir += self.cont_alpha * (rng.normal(size=N_JOINTS) - self.cont_dir)
        self.owed[state] += budget
        pay = self.pace * self.owed[state]
        self.owed[state] -= pay
        norm = float(np.abs(self.cont_dir).sum())
        return pay * self.cont_dir / norm if norm > 1e-12 else np.zeros(N_JOINTS)

    # public -----------------------------------------------------------------------------
    def muscle(self, age: float) -> float:
        if not self.weak_early_muscle:
            return 1.0
        return self.muscle_start + (1.0 - self.muscle_start) * min(max(age, 0.0), 1.0)

    def step(self, state: str, age: float) -> np.ndarray:
        twitch = self._twitch(state)
        self.last_twitch = twitch
        core = twitch if self.twitches else self._continuous(state, float(np.abs(twitch).sum()))
        cmd = np.clip((core + self._wake(state)) * self.muscle(age), -1.0, 1.0)
        if self.silent_left > 0:
            self.silent_left -= 1
            cmd = np.zeros(N_JOINTS)
        return cmd.astype(np.float32)

    def hold_silent(self, steps: int) -> None:
        """Experimenter holds the motor generator silent (no label reaches the learner)."""
        self.silent_left = max(self.silent_left, int(steps))

    def state_dict(self) -> dict[str, Any]:
        return {"imp_left": self.imp_left.copy(), "imp_amp": self.imp_amp.copy(), "refr": self.refr.copy(),
                "gap_left": self.gap_left, "wake_x": self.wake_x.copy(),
                "wake_shared_x": self.wake_shared_x.copy(), "wake_moving": self.wake_moving,
                "wake_left": self.wake_left, "cont_dir": self.cont_dir.copy(), "owed": dict(self.owed),
                "silent_left": self.silent_left, "rng_twitch": rng_state(self.rng_twitch),
                "rng_wake": rng_state(self.rng_wake), "rng_cont": rng_state(self.rng_cont)}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.imp_left = np.array(s["imp_left"], int)
        self.imp_amp = np.array(s["imp_amp"], float)
        self.refr = np.array(s["refr"], int)
        self.gap_left = int(s["gap_left"])
        self.wake_x = np.array(s["wake_x"], float)
        self.wake_shared_x = np.array(s["wake_shared_x"], float)
        self.wake_moving = bool(s["wake_moving"])
        self.wake_left = int(s["wake_left"])
        self.cont_dir = np.array(s["cont_dir"], float)
        self.owed = {k: float(v) for k, v in dict(s["owed"]).items()}
        self.silent_left = int(s["silent_left"])
        set_rng_state(self.rng_twitch, s["rng_twitch"])
        set_rng_state(self.rng_wake, s["rng_wake"])
        set_rng_state(self.rng_cont, s["rng_cont"])
