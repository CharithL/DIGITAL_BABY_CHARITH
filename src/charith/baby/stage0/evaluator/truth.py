"""Statistics computed from ``Truth`` only: contact frequency, diversity and structure."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..types import CONTACT_SOURCES, REGIONS, Truth

N_REG = len(REGIONS)


def _median_from_hist(hist: np.ndarray, edges: np.ndarray) -> float:
    total = hist.sum()
    if total == 0:
        return float("nan")
    k = int(np.searchsorted(np.cumsum(hist), total / 2.0))
    return float(0.5 * (edges[k] + edges[k + 1]))


class ContactStats:
    """Contact onsets, contact time, receptor-set diversity and the structure of touch.

    Structure (review section 1, logged for every environment):

    * duty cycle: share of steps with any touch, overall and per body region;
    * contact episodes: lengths of runs of consecutive touched steps per receptor (runs still
      open at the end are included, censored);
    * correlation of pressure changes ``dp_i(t) = p_i(t) - p_i(t-1)`` between receptor pairs,
      mean over pairs within one region vs pairs across regions (receptors whose pressure never
      changes are left out);
    * wall pressure while in contact: median and share saturated at 1;
    * twitch locality: for each single-joint twitch onset, ``|dp|`` per receptor summed over the
      ``twitch_window`` steps from the onset, minus the same sum over the window just before
      (the background: drift, other limbs). Among twitches that change touch on the moving limb,
      the share of the excess change that falls on that limb's receptors.
    """

    def __init__(self, window: int = 1000, twitch_window: int = 3):
        self.window = int(window)
        self.twitch_window = int(twitch_window)
        self.prev: np.ndarray | None = None
        self.steps = 0
        self.contact_steps = 0
        self.onsets = 0
        self.onsets_by_region = np.zeros(N_REG)
        self.onsets_by_source = np.zeros(len(CONTACT_SOURCES))
        self.active_steps = np.zeros(48)
        self.coactive = np.zeros((48, 48))
        self.sets_total: set[bytes] = set()
        self._window_sets: set[bytes] = set()
        self.window_distinct: list[int] = []
        self.region: np.ndarray | None = None
        # structure
        self.region_steps = np.zeros(N_REG)
        self.steps_without_torso = 0
        self.run = np.zeros(48, np.int64)
        self.episodes: list[list[int]] = [[] for _ in range(N_REG)]
        self.censored: list[list[int]] = [[] for _ in range(N_REG)]   # closed at a segment start (ladder)
        self.prev_p: np.ndarray | None = None
        self.n_dp = 0
        self.s1 = np.zeros(48)
        self.s2 = np.zeros((48, 48))
        self.edges = np.linspace(0.0, 1.0, 101)
        self.region_pressure_hist = np.zeros((N_REG, 100))   # pressure of touched receptors, by region
        self.region_patch_hist = np.zeros((N_REG, 49))       # touched receptors per touched region and step
        self.self_pressure_hist = np.zeros(100)              # self-touch: pressure, patch, episode length
        self.self_patch_hist = np.zeros(49)
        self.self_run = 0
        self.self_episodes: list[int] = []
        self._pending: dict[str, list] = {"self": [], "region": [], "region_p": [], "wall": []}
        self._n_pending = 0
        self.wall_hist = np.zeros(100)
        self.wall_saturated = 0
        self.prev_moving: np.ndarray | None = None
        self.dp_hist: list[np.ndarray] = []           # the last ``twitch_window`` |dp| vectors
        self.twitch_windows: list[dict[str, Any]] = []
        self.twitch_shares: list[float] = []
        self.twitches = 0
        self.touching_twitches = 0

    def update(self, truth: Truth) -> dict[str, int]:
        active = truth.contact_source > 0
        if self.region is None:
            self.region = truth.receptor_region.copy()
        new = active & ~self.prev if self.prev is not None else np.zeros_like(active)
        self.prev = active
        self.steps += 1
        n_new = int(new.sum())
        self.onsets += n_new
        if n_new:
            self.onsets_by_region += np.bincount(truth.receptor_region[new], minlength=N_REG)
            self.onsets_by_source += np.bincount(truth.contact_source[new], minlength=len(CONTACT_SOURCES))
        if active.any():
            self.contact_steps += 1
            key = np.packbits(active).tobytes()
            self.sets_total.add(key)
            self._window_sets.add(key)
            self.active_steps += active
            idx = np.flatnonzero(active)
            self.coactive[np.ix_(idx, idx)] += 1
        if self.steps % self.window == 0:
            self.window_distinct.append(len(self._window_sets))
            self._window_sets = set()
        self._structure_update(truth, active)
        src = truth.contact_source
        return {"n_contact": int(active.sum()), "n_onsets": n_new, "n_wall": int((src == 1).sum()),
                "n_self": int((src == 2).sum()), "n_ext": int((src == 3).sum())}

    def begin_segment(self) -> None:
        """Exposure ladder: a segment start jumps in age and time of day, so nothing measured spans
        it. Open contact episodes (per receptor and self-touch) are closed there, censored, as at the
        end of a run; the segment's first step is a new baseline for onsets and pressure changes;
        twitch-locality windows still open are dropped. Legacy runs never call this."""
        if self.region is not None:
            for i in np.flatnonzero(self.run > 0):
                self.censored[self.region[i]].append(int(self.run[i]))
        self.run = np.zeros(48, np.int64)
        if self.self_run:
            self.self_episodes.append(self.self_run)
            self.self_run = 0
        self.prev = None
        self.prev_p = None
        self.prev_moving = None
        self.dp_hist = []
        self.twitch_windows = []

    def episode_lengths(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Per region: every contact-episode length in steps, and whether it is censored (closed at
        a segment start, or still open at the end; its true length is at least this)."""
        cut = [list(c) for c in self.censored]
        if self.region is not None:
            for i in np.flatnonzero(self.run > 0):
                cut[self.region[i]].append(int(self.run[i]))
        lengths = [np.asarray(list(e) + c, np.int64) for e, c in zip(self.episodes, cut)]
        flags = [np.r_[np.zeros(len(e), bool), np.ones(len(c), bool)] for e, c in zip(self.episodes, cut)]
        return lengths, flags

    def _structure_update(self, truth: Truth, active: np.ndarray) -> None:
        region = self.region
        self.region_steps += np.bincount(region[active], minlength=N_REG) > 0
        self.steps_without_torso += bool(np.any(active & (region != 1)))
        ended = ~active & (self.run > 0)
        for i in np.flatnonzero(ended):
            self.episodes[region[i]].append(int(self.run[i]))
        self.run = np.where(active, self.run + 1, 0)
        extra = truth.extra or {}
        torque = extra.get("torque")
        if torque is not None:
            moving = np.abs(np.asarray(torque, float)) > 0
            if self.prev_moving is not None:
                onset = moving & ~self.prev_moving
                if moving.sum() == 1 and onset.sum() == 1 and len(self.dp_hist) == self.twitch_window:
                    joint = int(np.flatnonzero(moving)[0])          # a single-joint twitch begins
                    self.twitch_windows.append({"region": 2 + joint // 2, "left": self.twitch_window,
                                                "base": np.sum(self.dp_hist, axis=0), "win": np.zeros(48)})
            self.prev_moving = moving
        p = extra.get("pressure")
        if p is None:
            return
        p = np.asarray(p, float)
        own = truth.contact_source == 2
        if own.any():
            self.self_patch_hist[int(own.sum())] += 1
            self._pending["self"].append(p[own])
            self.self_run += 1
        elif self.self_run:
            self.self_episodes.append(self.self_run)
            self.self_run = 0
        if active.any():
            counts = np.bincount(region[active], minlength=N_REG)
            touched = np.flatnonzero(counts)
            self.region_patch_hist[touched, counts[touched]] += 1
            self._pending["region"].append(region[active])
            self._pending["region_p"].append(p[active])
        wall = truth.contact_source == 1
        if wall.any():
            self._pending["wall"].append(p[wall])
            self.wall_saturated += int(np.sum(p[wall] >= 0.999))
        self._n_pending += 1
        if self._n_pending >= 1000:
            self._flush_histograms()
        if self.prev_p is not None:
            dp = p - self.prev_p
            self.s1 += dp
            self.s2 += np.outer(dp, dp)
            self.n_dp += 1
            adp = np.abs(dp)
            for w in self.twitch_windows:
                w["win"] += adp
                w["left"] -= 1
            for w in [w for w in self.twitch_windows if w["left"] <= 0]:
                self._close_twitch(w)
            self.twitch_windows = [w for w in self.twitch_windows if w["left"] > 0]
            self.dp_hist = (self.dp_hist + [adp])[-self.twitch_window:]
        self.prev_p = p

    def _close_twitch(self, w: dict[str, Any]) -> None:
        self.twitches += 1
        limb = self.region == w["region"]
        if w["win"][limb].sum() <= 0:
            return                                              # the moving limb touched nothing
        self.touching_twitches += 1
        excess = np.maximum(w["win"] - w["base"], 0.0)
        total = excess.sum()
        if total > 0:
            self.twitch_shares.append(float(excess[limb].sum() / total))

    def _flush_histograms(self) -> None:
        """Bin the buffered pressures (integer counts: identical to binning them step by step)."""
        pend = self._pending
        if pend["self"]:
            self.self_pressure_hist += np.histogram(np.clip(np.concatenate(pend["self"]), 0.0, 1.0), bins=self.edges)[0]
        if pend["region"]:
            reg, val = np.concatenate(pend["region"]), np.clip(np.concatenate(pend["region_p"]), 0.0, 1.0)
            for r in range(N_REG):
                sel = reg == r
                if sel.any():
                    self.region_pressure_hist[r] += np.histogram(val[sel], bins=self.edges)[0]
        if pend["wall"]:
            self.wall_hist += np.histogram(np.clip(np.concatenate(pend["wall"]), 0.0, 1.0), bins=self.edges)[0]
        self._pending = {k: [] for k in pend}
        self._n_pending = 0

    def summary(self) -> dict[str, Any]:
        self._flush_histograms()
        per_k = 1000.0 / max(self.steps, 1)
        out: dict[str, Any] = {
            "contact_onsets_per_1000": self.onsets * per_k,
            "contact_step_fraction": self.contact_steps / max(self.steps, 1),
            "distinct_sets_total": len(self.sets_total),
            "distinct_sets_per_1000": (float(np.mean(self.window_distinct)) if self.window_distinct
                                       else float(len(self._window_sets))),
            "onsets_per_1000_by_region": {r: float(v * per_k) for r, v in zip(REGIONS, self.onsets_by_region)},
            "onsets_per_1000_by_source": {s: float(v * per_k) for s, v in
                                          zip(CONTACT_SOURCES, self.onsets_by_source) if s != "none"},
            "receptors_ever_touched": int((self.active_steps > 0).sum()),
        }
        out.update(self.structure())
        out.update(self.touch_structure())
        return out

    def structure(self) -> dict[str, float]:
        """Correlation structure: how much co-contact stays within a body region."""
        if self.region is None or self.contact_steps == 0:
            return {"within_region_coactivation": float("nan"), "touch_entropy_bits": float("nan")}
        co = self.coactive.copy()
        np.fill_diagonal(co, 0.0)
        same = self.region[:, None] == self.region[None, :]
        total = co.sum()
        within = float(co[same].sum() / total) if total > 0 else float("nan")
        p = self.active_steps / max(self.active_steps.sum(), 1e-12)
        nz = p[p > 0]
        return {"within_region_coactivation": within,
                "touch_entropy_bits": float(-(nz * np.log2(nz)).sum())}

    def touch_structure(self) -> dict[str, Any]:
        steps = max(self.steps, 1)
        res: dict[str, Any] = {"region_duty": {r: float(self.region_steps[k] / steps) for k, r in enumerate(REGIONS)},
                               "duty_without_torso": float(self.steps_without_torso / steps)}
        episodes = [list(e) + list(c) for e, c in zip(self.episodes, self.censored)]   # censored at segments
        if self.region is not None:
            for i in np.flatnonzero(self.run > 0):          # open (censored) episodes
                episodes[self.region[i]].append(int(self.run[i]))
        allep = [x for e in episodes for x in e]
        res["episode_steps"] = {
            "mean": float(np.mean(allep)) if allep else float("nan"),
            "median": float(np.median(allep)) if allep else float("nan"),
            "n": len(allep),
            "by_region": {r: {"mean": float(np.mean(e)) if e else float("nan"),
                              "median": float(np.median(e)) if e else float("nan"), "n": len(e)}
                          for r, e in zip(REGIONS, episodes)}}
        res["dp_correlation"] = self._dp_correlation()
        n_wall = int(self.wall_hist.sum())
        res["wall_pressure_in_contact"] = {
            "median": _median_from_hist(self.wall_hist, self.edges),
            "saturated_share": float(self.wall_saturated / n_wall) if n_wall else float("nan"),
            "receptor_steps": n_wall}
        res["probe_match"] = self.probe_match()
        res["self_touch_match"] = self.self_touch_match()
        sh = np.array(self.twitch_shares)
        res["twitch_locality"] = {"mean_share": float(sh.mean()) if sh.size else float("nan"),
                                  "median_share": float(np.median(sh)) if sh.size else float("nan"),
                                  "n_twitches": int(self.twitches),
                                  "touching_share": float(self.touching_twitches / self.twitches) if self.twitches else float("nan"),
                                  "n_touching": int(sh.size)}
        return res

    def probe_match(self) -> dict[str, Any]:
        self._flush_histograms()
        """The run's own contact pressure and patch size, per region (median over touched steps),
        for probe touches that match what the body actually felt (review section 2)."""
        counts = np.arange(49)
        out: dict[str, Any] = {"pressure": {}, "patch": {}}
        for k, r in enumerate(REGIONS):
            ph = self.region_patch_hist[k]
            if ph.sum() == 0:
                out["pressure"][r] = float("nan")
                out["patch"][r] = float("nan")
                continue
            out["pressure"][r] = _median_from_hist(self.region_pressure_hist[k], self.edges)
            cum = np.cumsum(ph)
            out["patch"][r] = float(counts[int(np.searchsorted(cum, cum[-1] / 2.0))])
        allp = self.region_pressure_hist.sum(axis=0)
        out["pressure_all"] = _median_from_hist(allp, self.edges)
        ph = self.region_patch_hist.sum(axis=0)
        cum = np.cumsum(ph)
        out["patch_all"] = float(counts[int(np.searchsorted(cum, cum[-1] / 2.0))]) if cum[-1] > 0 else float("nan")
        return out

    def self_touch_match(self) -> dict[str, float]:
        self._flush_histograms()
        """Median pressure, patch size (receptors) and episode length (steps) of self-touch, for
        external touches matched to the run's own self-touch (review section 4)."""
        n = self.self_patch_hist.sum()
        if n == 0:
            return {"pressure": float("nan"), "patch": float("nan"), "duration": float("nan"), "steps": 0}
        cum = np.cumsum(self.self_patch_hist)
        patch = float(np.arange(49)[int(np.searchsorted(cum, cum[-1] / 2.0))])
        eps = self.self_episodes + ([self.self_run] if self.self_run else [])
        return {"pressure": _median_from_hist(self.self_pressure_hist, self.edges), "patch": patch,
                "duration": float(np.median(eps)) if eps else float("nan"), "steps": int(n)}

    def _dp_correlation(self) -> dict[str, Any]:
        nan = float("nan")
        empty = {"within": nan, "across": nan, "ratio": nan, "valid_receptors": 0,
                 "pairs_within": 0, "pairs_across": 0, "within_by_region": {r: nan for r in REGIONS}}
        if self.region is None or self.n_dp < 2:
            return empty
        n = float(self.n_dp)
        mu = self.s1 / n
        cov = self.s2 / n - np.outer(mu, mu)
        sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
        valid = sd > 1e-9
        if valid.sum() < 2:
            return {**empty, "valid_receptors": int(valid.sum())}
        corr = cov / np.maximum(np.outer(sd, sd), 1e-300)
        i, j = np.triu_indices(48, 1)
        keep = valid[i] & valid[j]
        i, j = i[keep], j[keep]
        c = corr[i, j]
        same = self.region[i] == self.region[j]
        within = float(c[same].mean()) if same.any() else nan
        across = float(c[~same].mean()) if (~same).any() else nan
        by_region = {}
        for k, r in enumerate(REGIONS):
            sel = same & (self.region[i] == k)
            by_region[r] = float(c[sel].mean()) if sel.any() else nan
        ratio = within / across if (np.isfinite(across) and across > 0) else nan
        return {"within": within, "across": across, "ratio": ratio, "valid_receptors": int(valid.sum()),
                "pairs_within": int(same.sum()), "pairs_across": int((~same).sum()),
                "within_by_region": by_region}
