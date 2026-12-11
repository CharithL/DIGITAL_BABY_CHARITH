"""Anticipation benchmark (change log 38, after Reissland et al. 2014).

Events: self-made hand-to-face contacts, i.e. the onset of a forearm-head overlap with an arm
command in the previous ``command_window`` steps. P_s(d) is the forward model's prediction, made
at loop step s, of the mean normalised touch on the head channels ``d`` observations ahead. A
prediction made at loop step s with horizon d targets the observation produced by loop step
s + d - 1, so a contact first observed after loop step T was *anticipated* at horizon d if

    P_{T+1-d}(d) - P_{T+1-d-lookback}(d) > 0,

i.e. the prediction of the contact frame rose over the ``lookback`` steps before it was made.

Controls: arm-movement onsets (an arm command after a step without one, no hand-face contact on
the step before) not followed by a hand-face contact onset within ``control_window`` steps,
scored as if a contact had happened ``latency`` steps after the onset. Each event is matched to the
control in the same age bin with the nearest hand-to-head surface gap at the window start (the
step of the earlier prediction). Anticipation index = share anticipated among events - share among
their matched controls, per age bin, for the action model and for its twin (scored identically).
Movement-to-contact latencies (contact step - latest arm-movement onset, at most ``max_latency``)
are collected to freeze ``latency`` from calibration runs. No look-back crosses a segment start.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

RING = 128


class Anticipation:
    def __init__(self, P: Mapping[str, Any]):
        self.ds = tuple(int(d) for d in P["horizons"])
        self.lookback = int(P["lookback"])
        self.cmd_window = int(P["command_window"])
        self.ctrl_window = int(P["control_window"])
        self.latency = int(P["latency"])
        self.max_latency = int(P["max_latency"])
        self.bins = tuple(float(b) for b in P["age_bins"])
        nd = len(self.ds)
        self.pa = np.full((RING, nd), np.nan)          # action model, P_s(d) by loop step s
        self.pt = np.full((RING, nd), np.nan)          # twin
        self.gap = np.full(RING, np.nan)               # hand-head surface gap after loop step s
        self.arm = np.zeros(RING, bool)
        self.hh = np.zeros(RING, bool)
        self.head: np.ndarray | None = None
        self.seg_t0 = 0
        self.first = True
        self.last_onset: int | None = None
        self.pending: list[int] = []                    # onset steps of candidate controls
        self.events: list[tuple] = []                   # (bin, gaps(d), anticipated action(d), twin(d))
        self.controls: list[tuple] = []
        self.latencies: list[int] = []

    def begin_segment(self, t0: int) -> None:
        self.seg_t0 = int(t0)
        self.first = True
        self.last_onset = None
        self.pending = []

    def _bin(self, week: float) -> int:
        return int(min(max(np.searchsorted(self.bins, week, side="right") - 1, 0), len(self.bins) - 2))

    def _score(self, c: int) -> tuple | None:
        """Anticipation flags for a (real or virtual) contact first observed after loop step c - 1."""
        gaps, act, twin = [], [], []
        for k, d in enumerate(self.ds):
            s1, s0 = c - d, c - d - self.lookback
            if s0 < self.seg_t0 or s1 < s0:
                return None
            a1, a0 = self.pa[s1 % RING, k], self.pa[s0 % RING, k]
            b1, b0 = self.pt[s1 % RING, k], self.pt[s0 % RING, k]
            if not np.all(np.isfinite([a1, a0, b1, b0])):
                return None
            gaps.append(float(self.gap[s0 % RING]))
            act.append(bool(a1 - a0 > 0))
            twin.append(bool(b1 - b0 > 0))
        return tuple(gaps), tuple(act), tuple(twin)

    def update(self, t: int, truth, predictor) -> None:
        """One loop step. Movement-to-contact latencies come from Truth alone, so they are collected
        with the forward model off too (step 4 freezes ``latency`` from runs with learners off);
        without a predictor no event or control can be scored."""
        if self.head is None:
            self.head = np.asarray(truth.receptor_region) == 0
        i = t % RING
        if predictor is None:
            self.pa[i] = np.nan
            self.pt[i] = np.nan
        else:
            la, lt = predictor.action.last_pred, predictor.twin.last_pred
            for k, d in enumerate(self.ds):
                self.pa[i, k] = float(la[d][:48][self.head].mean()) if d in la else np.nan
                self.pt[i, k] = float(lt[d][:48][self.head].mean()) if d in lt else np.nan
        ex = truth.extra
        self.gap[i] = float(ex["hand_head_gap"])
        arm = bool(np.any(np.asarray(ex["torque"])[:4] != 0))
        hh = bool(ex["hand_head"])
        self.arm[i], self.hh[i] = arm, hh
        if self.first:                                  # a contact present at a segment start is no onset
            self.first = False
            return
        prev = (t - 1) % RING
        week = float(ex["week"])
        if arm and not self.arm[prev] and not self.hh[prev]:
            self.last_onset = t
            self.pending.append(t)
        onset = hh and not self.hh[prev]
        if onset:
            self.pending = [m for m in self.pending if t > m + self.ctrl_window - 1]
            recent = [self.arm[(t - j) % RING] for j in range(self.cmd_window) if t - j >= self.seg_t0]
            if any(recent):
                if self.last_onset is not None and t - self.last_onset <= self.max_latency:
                    self.latencies.append(t - self.last_onset)
                s = self._score(t + 1)
                if s is not None:
                    self.events.append((self._bin(week), *s))
        ready = max(self.ctrl_window - 1, self.latency)   # window closed and the virtual contact past
        done = [m for m in self.pending if t >= m + ready]
        for m in done:
            s = self._score(m + self.latency + 1)
            if s is not None:
                self.controls.append((self._bin(week), *s))
        self.pending = [m for m in self.pending if t < m + ready]

    def summary(self) -> dict[str, Any]:
        nan = float("nan")
        nb = len(self.bins) - 1
        out: dict[str, Any] = {"horizons": list(self.ds), "n_events": len(self.events), "n_controls": len(self.controls),
                               "latency_median": float(np.median(self.latencies)) if self.latencies else nan,
                               "latency_n": len(self.latencies), "latency_used": self.latency, "by_horizon": {}}
        for k, d in enumerate(self.ds):
            rows = []
            for b in range(nb):
                ev = [e for e in self.events if e[0] == b]
                ct = [c for c in self.controls if c[0] == b]
                row: dict[str, Any] = {"weeks": [self.bins[b], self.bins[b + 1]], "events": len(ev), "controls": len(ct)}
                for name, j in (("action", 2), ("twin", 3)):
                    if not ev or not ct:
                        row[f"{name}_index"] = nan
                        row[f"{name}_events_share"] = nan
                        continue
                    cg = np.array([c[1][k] for c in ct])
                    matched = [ct[int(np.argmin(np.abs(cg - e[1][k])))] for e in ev]
                    se = float(np.mean([e[j][k] for e in ev]))
                    sc = float(np.mean([m[j][k] for m in matched]))
                    row[f"{name}_events_share"] = se
                    row[f"{name}_controls_share"] = sc
                    row[f"{name}_index"] = se - sc
                rows.append(row)
            out["by_horizon"][str(d)] = rows
        return out
