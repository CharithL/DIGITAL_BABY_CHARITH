"""Visual map: competitive normalised Hebbian learning on 5 x 5 retinal patches.

    y = winner-take-all of w x (lateral competition)
    w_winner <- (w_winner + eta * x) / ||w_winner + eta * x||

Updates every ``every`` steps. The learning rate follows the vision plasticity dial. Visual input
reaches only this map.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..config import Stage0Config
from ..seeds import rng_state, set_rng_state


class VisualMap:
    def __init__(self, cfg: Stage0Config, rng: np.random.Generator):
        P = cfg.p("visual_map")
        self.units = int(P["units"])
        self.patch = int(P["patch"])
        self.eta = float(P["eta"])
        self.every = int(P["every"])
        self.plastic = cfg.visual_plasticity
        self.rng = rng
        w = rng.random((self.units, self.patch * self.patch))
        self.w = w / np.linalg.norm(w, axis=1, keepdims=True)
        self.updates = 0
        self.wins = np.zeros(self.units, np.int64)
        self.calls = 0

    def sample_patch(self, retina: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        rng = rng or self.rng
        r = int(rng.integers(retina.shape[0] - self.patch + 1))
        c = int(rng.integers(retina.shape[1] - self.patch + 1))
        return retina[r:r + self.patch, c:c + self.patch].ravel().astype(float)

    def learn_patch(self, x: np.ndarray, rate: float) -> int:
        if not np.any(x):
            return -1
        k = int(np.argmax(self.w @ x))
        if self.plastic and rate > 0:
            v = self.w[k] + rate * x
            self.w[k] = v / np.linalg.norm(v)
            self.updates += 1
        self.wins[k] += 1
        return k

    def step(self, retina: np.ndarray, plasticity: float, learn: bool) -> int:
        self.calls += 1
        if self.calls % self.every:
            return -1
        x = self.sample_patch(retina)
        return self.learn_patch(x, self.eta * plasticity if learn else 0.0)

    def reconstruction(self, X: np.ndarray) -> float:
        """Mean best cosine between test patches and the map's units (non-empty patches only)."""
        X = X[np.any(X, axis=1)]
        if X.size == 0:
            return float("nan")
        Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
        return float(np.mean(np.max(Xn @ self.w.T, axis=1)))

    def state_dict(self) -> dict[str, Any]:
        return {"w": self.w.copy(), "updates": self.updates, "wins": self.wins.copy(), "calls": self.calls,
                "rng": rng_state(self.rng)}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.w = np.array(s["w"], float)
        self.updates = int(s["updates"])
        self.wins = np.array(s["wins"], np.int64)
        self.calls = int(s["calls"])
        set_rng_state(self.rng, s["rng"])


def rf_metrics(w: np.ndarray, patch: int, min_anisotropy: float) -> dict[str, float]:
    """Receptive-field localisation (energy within 3 x 3 of the peak) and orientation diversity.

    Orientation per RF from the energy-weighted second moment of pixel coordinates; anisotropy
    (l1 - l2) / (l1 + l2). Diversity = circular spread of 2*theta over oriented RFs (anisotropy at
    least ``min_anisotropy``) times the share of RFs that are oriented (declared definition)."""
    yy, xx = np.mgrid[0:patch, 0:patch]
    loc, theta, aniso = [], [], []
    for row in w:
        E = row.reshape(patch, patch) ** 2
        tot = E.sum()
        pr, pc = np.unravel_index(int(np.argmax(E)), E.shape)
        win = E[max(pr - 1, 0):pr + 2, max(pc - 1, 0):pc + 2].sum()
        loc.append(win / tot if tot > 0 else 0.0)
        my, mx = (E * yy).sum() / tot, (E * xx).sum() / tot
        cxx = (E * (xx - mx) ** 2).sum() / tot
        cyy = (E * (yy - my) ** 2).sum() / tot
        cxy = (E * (xx - mx) * (yy - my)).sum() / tot
        l1 = 0.5 * (cxx + cyy) + np.sqrt(0.25 * (cxx - cyy) ** 2 + cxy ** 2)
        l2 = 0.5 * (cxx + cyy) - np.sqrt(0.25 * (cxx - cyy) ** 2 + cxy ** 2)
        aniso.append((l1 - l2) / (l1 + l2) if l1 + l2 > 0 else 0.0)
        theta.append(0.5 * np.arctan2(2 * cxy, cxx - cyy))
    aniso, theta = np.array(aniso), np.array(theta)
    oriented = aniso >= min_anisotropy
    if oriented.any():
        spread = 1.0 - abs(np.mean(np.exp(2j * theta[oriented])))
    else:
        spread = 0.0
    return {"localisation": float(np.mean(loc)), "orientation_diversity": float(spread * oriented.mean()),
            "orientation_spread": float(spread), "oriented_share": float(oriented.mean()),
            "mean_anisotropy": float(aniso.mean()), "chance_localisation": 9.0 / patch ** 2}
