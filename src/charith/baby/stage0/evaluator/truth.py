"""Statistics computed from ``Truth`` only: contact frequency, diversity and structure."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..types import CONTACT_SOURCES, REGIONS, Truth


class ContactStats:
    """Contact onsets (receptor 0 -> >0 transitions), contact time and receptor-set diversity."""

    def __init__(self, window: int = 1000):
        self.window = int(window)
        self.prev: np.ndarray | None = None
        self.steps = 0
        self.contact_steps = 0
        self.onsets = 0
        self.onsets_by_region = np.zeros(len(REGIONS))
        self.onsets_by_source = np.zeros(len(CONTACT_SOURCES))
        self.active_steps = np.zeros(48)
        self.coactive = np.zeros((48, 48))
        self.sets_total: set[bytes] = set()
        self._window_sets: set[bytes] = set()
        self.window_distinct: list[int] = []
        self.region: np.ndarray | None = None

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
            self.onsets_by_region += np.bincount(truth.receptor_region[new], minlength=len(REGIONS))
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
        src = truth.contact_source
        return {"n_contact": int(active.sum()), "n_onsets": n_new, "n_wall": int((src == 1).sum()),
                "n_self": int((src == 2).sum()), "n_ext": int((src == 3).sum())}

    def summary(self) -> dict[str, Any]:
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
