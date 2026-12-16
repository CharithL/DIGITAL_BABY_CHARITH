"""Body map: competitive Hebbian learning on a sheet, in three-factor form.

    b    = argmin_j ||x - w_j||^2 + lambda_usage * u_j        (usage homeostasis)
    h_jb = exp(-d_sheet(j, b)^2 / (2 radius(m)^2))           (or settled E/I activity, S6)
    w_j += eta(m) * M_t * h_jb * (x - w_j)
    u_j  = (1 - beta) u_j + beta [j == b]

``m`` is the touch maturation; ``eta`` keeps a floor above zero, so learning never stops.

Input (``body_map_input``, review section 2):

* ``split`` (default): a touch map on the 48 touch channels (like area 3b) and a position map on
  the 16 proprioceptive channels (like 3a), each an 8 x 8 sheet with the same rule;
* ``joint``: the S3 map on all 64 channels.

Touch learning is gated: the touch map, or the touch weights of the joint map, update only on
steps when some receptor is more than ``touch_gate`` from its running mean. Without the gate the
~97% of steps with no touch pull every touch weight towards "no touch".
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..config import Stage0Config


def sheet_d2(rows: int, cols: int) -> np.ndarray:
    yy, xx = np.divmod(np.arange(rows * cols), cols)
    return (yy[:, None] - yy[None, :]) ** 2 + (xx[:, None] - xx[None, :]) ** 2.0


class CompetitiveMap:
    """Shared by the body map and the sound map."""

    def __init__(self, n_in: int, P: Mapping, rng: np.random.Generator, homeostasis: bool):
        self.rows, self.cols = (int(v) for v in P["sheet"])
        self.n = self.rows * self.cols
        self.n_in = int(n_in)
        self.w = rng.normal(0.0, float(P["init_sd"]), (self.n, self.n_in))
        self.u = np.full(self.n, 1.0 / self.n)
        self.d2_sheet = sheet_d2(self.rows, self.cols)
        self.lam = float(P["lambda_usage"]) if homeostasis else 0.0
        self.beta = float(P["usage_beta"])
        self.eta0 = float(P["eta0"])
        self.radius = tuple(float(v) for v in P["radius"])
        self.sigma2 = float(P["drive_sigma2"])
        self.updates = 0
        self.wins = np.zeros(self.n, np.int64)

    def distances(self, x: np.ndarray) -> np.ndarray:
        diff = self.w - x
        return np.einsum("ij,ij->i", diff, diff)

    def distances_batch(self, X: np.ndarray) -> np.ndarray:
        return (np.sum(X ** 2, axis=1)[:, None] + np.sum(self.w ** 2, axis=1)[None, :] - 2.0 * X @ self.w.T)

    def drive(self, d2: np.ndarray) -> np.ndarray:
        return np.exp(-np.maximum(d2, 0.0) / self.sigma2)

    def relative_drive(self, d2: np.ndarray, kappa: float) -> np.ndarray:
        """Scale-free feedforward drive: 1 at the best match, exp(-1/kappa) at the median.

        Works on one input (n,) or a batch (b, n); used by the E/I sheet so its regime does not
        depend on the absolute input scale."""
        d2 = np.atleast_2d(d2)
        rel = d2 - d2.min(axis=1, keepdims=True)
        scale = np.maximum(kappa * np.median(rel, axis=1, keepdims=True), 1e-9)
        out = np.exp(-rel / scale)
        return out[0] if out.shape[0] == 1 else out

    def winner(self, d2: np.ndarray) -> int:
        return int(np.argmin(d2 + self.lam * self.u))

    def gaussian(self, b: int, m: float) -> np.ndarray:
        r = self.radius[0] + (self.radius[1] - self.radius[0]) * m
        return np.exp(-self.d2_sheet[b] / (2.0 * r * r))

    def learn(self, x: np.ndarray, h: np.ndarray, rate: float, b: int, dims: np.ndarray | None = None) -> None:
        """One update; ``dims`` (bool, n_in) restricts it to some input dimensions."""
        if dims is None:
            self.w += (rate * h)[:, None] * (x - self.w)
        else:
            self.w[:, dims] += (rate * h)[:, None] * (x[dims] - self.w[:, dims])
        self.u *= 1.0 - self.beta
        self.u[b] += self.beta
        self.wins[b] += 1
        self.updates += 1

    def state_dict(self) -> dict[str, Any]:
        return {"w": self.w.copy(), "u": self.u.copy(), "updates": self.updates, "wins": self.wins.copy()}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.w = np.array(s["w"], float)
        self.u = np.array(s["u"], float)
        self.updates = int(s["updates"])
        self.wins = np.array(s["wins"], np.int64)


def make_map(cfg: Stage0Config, n_in: int, rng: np.random.Generator) -> CompetitiveMap:
    """A sheet with the body-map rule on ``n_in`` channels (touch map 48, position map 16)."""
    return CompetitiveMap(n_in, cfg.p("body_map"), rng, cfg.homeostasis)


class BodyMap(CompetitiveMap):
    """The joint S3 map on all 64 channels (``body_map_input: joint``)."""

    def __init__(self, cfg: Stage0Config, rng: np.random.Generator):
        super().__init__(64, cfg.p("body_map"), rng, cfg.homeostasis)

    def step(self, x: np.ndarray, M: float, m: float, plasticity: float,
             h: np.ndarray | None = None) -> tuple[int, np.ndarray]:
        d2 = self.distances(x)
        b = self.winner(d2)
        if h is None:
            h = self.gaussian(b, m)
        self.learn(x, h, self.eta0 * plasticity * M, b)
        return b, d2


class SheetLearner:
    """Couples a competitive map to maturation: Gaussian neighbourhood (S3) or settled E/I activity."""

    def __init__(self, cmap: CompetitiveMap, maturation, sense: str, lateral=None, kappa: float = 0.5):
        self.map = cmap
        self.maturation = maturation
        self.sense = sense
        self.lateral = lateral
        self.kappa = kappa

    def settled(self, d2: np.ndarray, age: float) -> np.ndarray:
        """Settling trace (S, ...) of the penalised, scale-free drive at this age."""
        drive = self.map.relative_drive(d2 + self.map.lam * self.map.u, self.kappa)
        g_I, tau_I = self.maturation.inhibition(self.sense, age)
        return self.lateral.settle(drive, self.maturation.gain(self.sense, age), g_I, tau_I)

    def step(self, x: np.ndarray, M: float, age: float, learn: bool,
             dims: np.ndarray | None = None) -> tuple[int, np.ndarray]:
        """One observation: returns (winner, activity). Learns only when ``learn``, and only on
        the input dimensions ``dims`` when given."""
        d2 = self.map.distances(x)
        b = self.map.winner(d2)
        if self.lateral is not None:
            h = self.settled(d2, age).mean(axis=0)
        else:
            h = self.map.gaussian(b, self.maturation.m(self.sense, age))
        if learn:
            self.map.learn(x, h, self.map.eta0 * self.maturation.plasticity(self.sense, age) * M, b, dims)
        activity = h if self.lateral is not None else self.map.drive(d2)
        return b, activity
