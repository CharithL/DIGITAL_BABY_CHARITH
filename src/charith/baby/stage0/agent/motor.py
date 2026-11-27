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

    def begin_segment(self, age: float, hour: float) -> None:
        """S2 movement has no slow state worth redrawing; impulses in flight end at the jump."""
        self.imp_left = np.zeros(N_JOINTS, int)
        self.wake_moving, self.wake_left = False, 0

    def extras(self) -> dict[str, Any]:
        return {"twitch_onsets": self.last_onsets}


AS, QR, WL = STATES


class WombMotor:
    """Movement under the realistic womb schedule (change log 35).

    * Twitches only in active sleep: isolated single-joint impulses of 1-3 steps at
      ``twitch_rate_per_s`` (0.5/s, every age), plus coordinated bouts of 2-4 joints at
      ``bout_rate_per_s``.
    * General movements (GMs): smooth multi-joint movement (the S2 wake drive: smoothed noise
      shared within a limb) in active sleep and wake-like states, never in quiet rest. Mean duration
      grows linearly from 3 s (24 weeks) to 9 s (40 weeks). The gap between GMs is set analytically
      so that movement (any nonzero command, twitch time included) is present f(g) of the time,
      17% at 24 weeks falling linearly to 7% at 40, given the clock's state shares:
      phi = (f - s_AS q_tw) / (s_AS (1 - q_tw) + s_WL) is the GM time share in moving states and
      the mean gap is D (1 - phi) / phi. With ``maternal_day`` the GM rate is multiplied by
      1 + a cos(2 pi (h - 21) / 24).
    * ``twitches=False``: the matched-budget continuous substitute of S2, per state.
    * ``weak_early_muscle`` scales every command with age, as in S2.
    """

    def __init__(self, cfg: Stage0Config, seeds: SeedTree, clock):
        P, M, W = cfg.p("womb_motor"), cfg.p("motor"), cfg.p("motor.wake")
        dt = cfg.dt_ms / 1000.0
        self.clock = clock
        self.twitches = cfg.twitches
        self.weak_early_muscle = cfg.weak_early_muscle
        self.muscle_start = float(M["muscle_start"])
        self.p_twitch = float(P["twitch_rate_per_s"]) * dt
        self.p_bout = float(P["bout_rate_per_s"]) * dt
        self.amp = tuple(float(v) for v in P["twitch_amplitude"])
        self.dur_p = np.array(P["duration_probs"], float)
        self.bout_size = tuple(int(v) for v in P["bout_size"])
        self.gm_steps = tuple(float(v) / dt for v in P["gm_duration_s"])
        self.gm_shape = float(P["gm_shape"])
        self.presence = tuple(float(v) for v in P["presence"])
        self.q_tw = (self.p_twitch + self.p_bout) * float(np.dot(self.dur_p, np.arange(1, 4)))
        self.drive_amp = float(W["amplitude"])
        self.drive_alpha = 1.0 / float(W["tau_steps"])
        self.drive_shared = float(W["shared_fraction"])
        ct = M["continuous"]
        self.pace = float(ct["pace"])
        self.cont_alpha = 1.0 / float(ct["tau_steps"])
        self.maternal = cfg.maternal_day
        if self.maternal:
            Pm = cfg.p("maternal")
            self.gm_amp, self.gm_peak = float(Pm["gm_amplitude"]), float(Pm["gm_peak_hour"])
        self.rng_twitch = seeds.child("womb_twitch")
        self.rng_gm = seeds.child("womb_gm")
        self.rng_drive = seeds.child("womb_drive")
        self.rng_cont = seeds.child("continuous")
        self.imp_left = np.zeros(N_JOINTS, int)
        self.imp_amp = np.zeros(N_JOINTS)
        self.drive_x = np.zeros(N_JOINTS)
        self.drive_shared_x = np.zeros(4)
        self.gm_left = 0
        self.gap_left = self._gap(0.0, 0.0)
        self.cont_dir = np.zeros(N_JOINTS)
        self.owed = {s: 0.0 for s in STATES}
        self.silent_left = 0
        self.last_twitch = np.zeros(N_JOINTS)
        self.last_onsets = 0
        self.last_bouts = 0
        self.gm_onset = False
        self.gm_active = False

    # schedule ---------------------------------------------------------------------------
    def gm_mean_steps(self, age: float) -> float:
        return self.gm_steps[0] + (self.gm_steps[1] - self.gm_steps[0]) * min(max(age, 0.0), 1.0)

    def presence_target(self, age: float) -> float:
        return self.presence[0] + (self.presence[1] - self.presence[0]) * min(max(age, 0.0), 1.0)

    def gm_share(self, age: float) -> float:
        """GM time share in moving states (active sleep, wake-like) that gives f(g) overall."""
        shares = self.clock.shares(age, 12.0) if not self.maternal else self._nominal_shares(age)
        s_as, s_wl = shares[AS], shares[WL]
        phi = (self.presence_target(age) - s_as * self.q_tw) / (s_as * (1.0 - self.q_tw) + s_wl)
        return float(min(max(phi, 1e-6), 0.95))

    def _nominal_shares(self, age: float) -> dict[str, float]:
        """Daily-average shares as declared (w = 1/3), used for the analytic GM rate."""
        if self.clock.regime(age) == "early":
            return self.clock.shares(age, 12.0)
        late = self.clock.late
        w = self.clock.w_base
        parts = {AS: late[AS], QR: (1.0 - w) * late[QR], WL: w * late[WL]}
        tot = sum(parts.values())
        return {s: v / tot for s, v in parts.items()}

    def rate_multiplier(self, hour: float) -> float:
        if not self.maternal:
            return 1.0
        return 1.0 + self.gm_amp * float(np.cos(2.0 * np.pi * (hour - self.gm_peak) / 24.0))

    def gap_mean_steps(self, age: float, hour: float) -> float:
        phi = self.gm_share(age)
        return self.gm_mean_steps(age) * (1.0 - phi) / phi / self.rate_multiplier(hour)

    def _gap(self, age: float, hour: float) -> int:
        return max(1, int(round(self.rng_gm.exponential(self.gap_mean_steps(age, hour)))))

    def _gm_length(self, age: float) -> int:
        mu = self.gm_mean_steps(age)
        return max(1, int(round(self.rng_gm.gamma(self.gm_shape, mu / self.gm_shape))))

    # components -------------------------------------------------------------------------
    def _twitch(self, state: str) -> np.ndarray:
        onsets = bouts = 0
        if state == AS:
            rng = self.rng_twitch
            r = rng.random()
            free = np.flatnonzero(self.imp_left == 0)
            k = 0
            if r < self.p_bout:
                k = min(free.size, int(rng.integers(self.bout_size[0], self.bout_size[1] + 1)))
                bouts = 1 if k else 0
            elif r < self.p_bout + self.p_twitch:
                k = min(free.size, 1)
                onsets = k
            if k:
                joints = rng.choice(free, size=k, replace=False)
                lo, hi = self.amp
                dur = int(rng.choice(3, p=self.dur_p)) + 1
                self.imp_amp[joints] = rng.uniform(lo, hi, k) * rng.choice((-1.0, 1.0), k)
                self.imp_left[joints] = dur
        out = np.where(self.imp_left > 0, self.imp_amp, 0.0)
        self.imp_left = np.maximum(self.imp_left - 1, 0)
        self.last_onsets, self.last_bouts = onsets, bouts
        return out

    def _gm(self, state: str, age: float, hour: float) -> np.ndarray:
        rng = self.rng_drive
        a = self.drive_alpha
        self.drive_x += a * (rng.normal(size=N_JOINTS) * np.sqrt(2.0 / a) - self.drive_x)
        self.drive_shared_x += a * (rng.normal(size=4) * np.sqrt(2.0 / a) - self.drive_shared_x)
        self.gm_onset = False
        if state == QR:
            self.gm_left, self.gm_active = 0, False
            return np.zeros(N_JOINTS)
        if self.gm_left <= 0:
            self.gap_left -= 1
            if self.gap_left > 0:
                self.gm_active = False
                return np.zeros(N_JOINTS)
            self.gm_left = self._gm_length(age)
            self.gm_onset = True
        self.gm_left -= 1
        self.gm_active = True
        if self.gm_left <= 0:
            self.gap_left = self._gap(age, hour)
        mix = self.drive_shared * self.drive_shared_x[LIMB_OF_JOINT] + (1.0 - self.drive_shared) * self.drive_x
        return self.drive_amp * mix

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

    def step(self, state: str, age: float, hour: float = 12.0) -> np.ndarray:
        twitch = self._twitch(state)
        self.last_twitch = twitch
        core = twitch if self.twitches else self._continuous(state, float(np.abs(twitch).sum()))
        cmd = np.clip((core + self._gm(state, age, hour)) * self.muscle(age), -1.0, 1.0)
        if self.silent_left > 0:
            self.silent_left -= 1
            cmd = np.zeros(N_JOINTS)
        return cmd.astype(np.float32)

    def begin_segment(self, age: float, hour: float) -> None:
        """Stationary GM phase at the new age and hour; impulses in flight end at the jump."""
        self.imp_left = np.zeros(N_JOINTS, int)
        mu = self.gm_mean_steps(age)
        gap = self.gap_mean_steps(age, hour)
        if self.rng_gm.random() < mu / (mu + gap):
            total = self.rng_gm.gamma(self.gm_shape + 1.0, mu / self.gm_shape)   # length-biased
            self.gm_left = max(1, int(round(self.rng_gm.random() * total)))
        else:
            self.gm_left = 0
            self.gap_left = max(1, int(round(self.rng_gm.exponential(gap))))

    def hold_silent(self, steps: int) -> None:
        """Experimenter holds the motor generator silent (no label reaches the learner)."""
        self.silent_left = max(self.silent_left, int(steps))

    def extras(self) -> dict[str, Any]:
        return {"twitch_onsets": self.last_onsets, "bout_onsets": self.last_bouts,
                "gm_onset": self.gm_onset, "gm_active": self.gm_active}

    def state_dict(self) -> dict[str, Any]:
        return {"imp_left": self.imp_left.copy(), "imp_amp": self.imp_amp.copy(),
                "drive_x": self.drive_x.copy(), "drive_shared_x": self.drive_shared_x.copy(),
                "gm_left": self.gm_left, "gap_left": self.gap_left, "cont_dir": self.cont_dir.copy(),
                "owed": dict(self.owed), "silent_left": self.silent_left,
                "flags": [self.last_onsets, self.last_bouts, int(self.gm_onset), int(self.gm_active)],
                "rng_twitch": rng_state(self.rng_twitch), "rng_gm": rng_state(self.rng_gm),
                "rng_drive": rng_state(self.rng_drive), "rng_cont": rng_state(self.rng_cont)}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.imp_left = np.array(s["imp_left"], int)
        self.imp_amp = np.array(s["imp_amp"], float)
        self.drive_x = np.array(s["drive_x"], float)
        self.drive_shared_x = np.array(s["drive_shared_x"], float)
        self.gm_left, self.gap_left = int(s["gm_left"]), int(s["gap_left"])
        self.cont_dir = np.array(s["cont_dir"], float)
        self.owed = {k: float(v) for k, v in dict(s["owed"]).items()}
        self.silent_left = int(s["silent_left"])
        f = [int(v) for v in s["flags"]]
        self.last_onsets, self.last_bouts, self.gm_onset, self.gm_active = f[0], f[1], bool(f[2]), bool(f[3])
        set_rng_state(self.rng_twitch, s["rng_twitch"])
        set_rng_state(self.rng_gm, s["rng_gm"])
        set_rng_state(self.rng_drive, s["rng_drive"])
        set_rng_state(self.rng_cont, s["rng_cont"])


def make_motor(cfg: Stage0Config, seeds: SeedTree, clock):
    return WombMotor(cfg, seeds, clock) if cfg.schedule == "realistic" else MotorGenerator(cfg, seeds)
