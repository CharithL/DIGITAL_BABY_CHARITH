"""Womb-schedule statistics for the step-4 targets (change log 40), accumulated online.

Per step (exposure ladder only): state shares by regime (before / from 32 weeks); wake-like time at
night; movement presence (any nonzero joint command; breathing is not a command) per age bin, in
the 24-26 and 38-40 week bins and in the 06-12 and 18-24 h windows; isolated twitches and bouts
per 30 min of active sleep and outside it; general-movement onsets and time; breathing presence
from 28 weeks and its frequency (rising zero crossings while on); walking share of daytime; the
wall scale at each segment start; and, for receptor adaptation, the share of steps with no limb
command and no breathing on which every torso receptor's output is below 0.1.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..types import STATES

AS, QR, WL = STATES
NARROW = ((24.0, 26.0), (38.0, 40.0))
HOUR_WINDOWS = {"06-12": (6.0, 12.0), "18-24": (18.0, 24.0)}


class ScheduleStats:
    def __init__(self, bins=(24, 28, 32, 36, 40), day_hours=(7.0, 23.0), switch_week: float = 32.0,
                 dt_s: float = 0.02):
        self.bins = tuple(float(b) for b in bins)
        nb = len(self.bins) - 1
        self.steps, self.moving, self.as_steps, self.moving_state_steps = (np.zeros(nb) for _ in range(4))
        self.twitches, self.bouts, self.gm_onsets, self.gm_steps = (np.zeros(nb) for _ in range(4))
        self.narrow = np.zeros((len(NARROW), 2))
        self.twitch_outside_as = 0
        self.regime = {r: {s: 0 for s in STATES} for r in ("early", "late")}
        self.switch = float(switch_week)
        self.day = tuple(float(h) for h in day_hours)
        self.wl_night = self.wl_total = 0
        self.hour_windows = {k: [0, 0] for k in HOUR_WINDOWS}
        self.breath_steps = self.breath_on = self.breath_rises = 0
        self.prev_signal = 0.0
        self.prev_breathing = False
        self.day_steps = self.walk_steps = 0
        self.scale: list[tuple[float, float]] = []
        self.t7 = [0, 0]
        self.dt_s = float(dt_s)
        self.torso: np.ndarray | None = None

    def begin_segment(self, week: float, scale: float) -> None:
        self.scale.append((float(week), float(scale)))
        self.prev_signal = 0.0
        self.prev_breathing = False

    def _bin(self, week: float) -> int:
        return int(min(max(np.searchsorted(self.bins, week, side="right") - 1, 0), len(self.bins) - 2))

    def update(self, out, truth) -> None:
        ex = truth.extra
        week, hour = float(ex["week"]), float(ex["hour"])
        b = self._bin(week)
        moving = bool(np.any(np.asarray(ex["torque"]) != 0))
        state = out.state
        e = out.extras
        self.steps[b] += 1
        self.moving[b] += moving
        for k, (lo, hi) in enumerate(NARROW):
            if lo <= week < hi:
                self.narrow[k] += (1, moving)
        tw, bo = int(e.get("twitch_onsets", 0)), int(e.get("bout_onsets", 0))
        if state == AS:
            self.as_steps[b] += 1
            self.twitches[b] += tw
            self.bouts[b] += bo
        else:
            self.twitch_outside_as += tw + bo
        if state != QR:
            self.moving_state_steps[b] += 1
        self.gm_onsets[b] += bool(e.get("gm_onset", False))
        self.gm_steps[b] += bool(e.get("gm_active", False))
        self.regime["early" if week < self.switch else "late"][state] += 1
        night = not (self.day[0] <= hour < self.day[1])
        if state == WL:
            self.wl_total += 1
            self.wl_night += night
        for key, (lo, hi) in HOUR_WINDOWS.items():
            if lo <= hour < hi:
                self.hour_windows[key][0] += moving
                self.hour_windows[key][1] += 1
        breathing = bool(ex.get("breathing", False))
        if week >= 28.0:
            self.breath_steps += 1
            self.breath_on += breathing
            sig = float(ex.get("breath_signal", 0.0))
            if breathing and self.prev_breathing and self.prev_signal <= 0.0 < sig:   # within an episode
                self.breath_rises += 1
            self.prev_signal = sig
        self.prev_breathing = breathing
        if not night:
            self.day_steps += 1
            self.walk_steps += bool(ex.get("walking", False))
        if self.torso is None:
            self.torso = truth.receptor_region == 1
        ro = ex.get("receptor_output")
        if ro is not None and not moving and not breathing:
            self.t7[0] += 1
            self.t7[1] += bool(np.all(np.asarray(ro)[self.torso] < 0.1))

    def summary(self, episodes: Mapping[str, Any] | None = None, steps_per_min: float = 3000.0) -> dict[str, Any]:
        dt = self.dt_s
        nan = float("nan")
        div = lambda a, b: float(a / b) if b else nan
        bins = []
        for b in range(len(self.bins) - 1):
            hours = self.steps[b] * dt / 3600.0
            bins.append({
                "weeks": [self.bins[b], self.bins[b + 1]], "steps": int(self.steps[b]),
                "movement_present": div(self.moving[b], self.steps[b]),
                "active_sleep_share": div(self.as_steps[b], self.steps[b]),
                "twitches_per_30min_active_sleep": div(self.twitches[b] * 1800.0, self.as_steps[b] * dt),
                "bouts_per_30min_active_sleep": div(self.bouts[b] * 1800.0, self.as_steps[b] * dt),
                "gm_per_hour": div(self.gm_onsets[b], hours),
                "gm_per_hour_moving_states": div(self.gm_onsets[b] * 3600.0, self.moving_state_steps[b] * dt),
                "gm_mean_s": div(self.gm_steps[b] * dt, self.gm_onsets[b])})
        regimes = {}
        for r, counts in self.regime.items():
            tot = sum(counts.values())
            regimes[r] = {"steps": tot, **{s: div(c, tot) for s, c in counts.items()}}
        out: dict[str, Any] = {
            "bins": bins,
            "narrow": {f"{int(lo)}-{int(hi)}": {"steps": int(n), "movement_present": div(m, n)}
                       for (lo, hi), (n, m) in zip(NARROW, self.narrow)},
            "twitch_onsets_outside_active_sleep": int(self.twitch_outside_as),
            "regimes": regimes,
            "wake_like_at_night": div(self.wl_night, self.wl_total), "wake_like_steps": int(self.wl_total),
            "movement_by_hour": {k: div(m, n) for k, (m, n) in self.hour_windows.items()},
            "breathing_share_from_28_weeks": div(self.breath_on, self.breath_steps),
            "breathing_hz": div(self.breath_rises, self.breath_on * dt),
            "walking_share_of_day": div(self.walk_steps, self.day_steps),
            "wall_scale_at_segments": self.scale,
            "torso_output_below_0_1_when_still": div(self.t7[1], self.t7[0]), "torso_still_steps": int(self.t7[0]),
        }
        if episodes:
            out["episode_mean_min"] = {k: div(v[1], v[0] * steps_per_min) for k, v in episodes.items()}
            out["episodes"] = {k: int(v[0]) for k, v in episodes.items()}
        return out
