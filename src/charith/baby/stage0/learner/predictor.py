"""Forward model of CHARITH's own sensations, and its action-blind twin.

Targets: the normalised sensory vector s (64) at horizons d in {1, 3, 10}.
Features: ``delays``  phi_t = [1, s_t .. s_{t-5}, a_t .. a_{t-5}]
          ``reservoir`` a fixed sparse random leaky network (128 units, spectral radius < 1)
          driven by [s_t, a_t]; phi_t = [1, s_t, z_t].
The twin is identical minus every action input.

A delay queue holds phi_t until its target s_{t+d} has arrived, so nothing is ever fitted to an
observation that did not exist when the prediction was made. Learning is normalised LMS with a
Huber error: W_d += eta * huber_grad(e) phi^T / (1 + ||phi||^2).
"""
from __future__ import annotations

from collections import deque
from typing import Any, Mapping

import numpy as np
from numpy.core.umath import clip as _clip      # the ufunc np.clip calls, without the wrapper

from ..types import N_PROPRIO, N_TOUCH

LOG_2PI = float(np.log(2.0 * np.pi))
_ONE = np.ones(1)          # the constant feature (read-only use: concatenation copies it)


def huber_grad(e: np.ndarray, delta: float) -> np.ndarray:
    return _clip(e, -delta, delta)


class DelayFeatures:
    def __init__(self, n_s: int, n_a: int, depth: int, with_actions: bool):
        self.n_s, self.n_a, self.depth = n_s, n_a, depth
        self.with_actions = with_actions
        self.s_hist = np.zeros((depth, n_s))
        self.a_hist = np.zeros((depth, n_a))
        self.dim = 1 + depth * n_s + (depth * n_a if with_actions else 0)

    def push(self, s: np.ndarray, a: np.ndarray) -> None:
        self.s_hist[1:] = self.s_hist[:-1]          # in place; the same rows as np.roll(..., 1, 0)
        self.s_hist[0] = s
        self.a_hist[1:] = self.a_hist[:-1]
        self.a_hist[0] = a

    def phi(self) -> np.ndarray:
        parts = [_ONE, self.s_hist.ravel()]
        if self.with_actions:
            parts.append(self.a_hist.ravel())
        return np.concatenate(parts)

    def state_dict(self) -> dict[str, Any]:
        return {"s_hist": self.s_hist.copy(), "a_hist": self.a_hist.copy()}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.s_hist = np.array(s["s_hist"], float)
        self.a_hist = np.array(s["a_hist"], float)


def make_reservoir(rng: np.random.Generator, n_in: int, P: Mapping) -> tuple[np.ndarray, np.ndarray]:
    n = int(P["units"])
    density = float(P["density"])
    W = rng.normal(0.0, 1.0, (n, n)) * (rng.random((n, n)) < density)
    radius = float(np.max(np.abs(np.linalg.eigvals(W))))
    W *= float(P["spectral_radius"]) / max(radius, 1e-12)
    W_in = rng.normal(0.0, float(P["input_scale"]), (n, n_in)) * (rng.random((n, n_in)) < float(P["input_density"]))
    return W, W_in


class ReservoirFeatures:
    def __init__(self, W: np.ndarray, W_in: np.ndarray, n_s: int, alpha: float, with_actions: bool):
        self.W = W
        self.W_in = W_in if with_actions else W_in[:, :n_s]
        self.n_s = n_s
        self.alpha = float(alpha)
        self.with_actions = with_actions
        self.z = np.zeros(W.shape[0])
        self.s = np.zeros(n_s)
        self.dim = 1 + n_s + W.shape[0]

    def push(self, s: np.ndarray, a: np.ndarray) -> None:
        u = np.concatenate([s, a]) if self.with_actions else s
        self.z = (1.0 - self.alpha) * self.z + self.alpha * np.tanh(self.W_in @ u + self.W @ self.z)
        self.s = s

    def phi(self) -> np.ndarray:
        return np.concatenate([np.ones(1), self.s, self.z])

    def state_dict(self) -> dict[str, Any]:
        return {"z": self.z.copy(), "s": self.s.copy()}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.z = np.array(s["z"], float)
        self.s = np.array(s["s"], float)


class LinearPredictor:
    """Readouts W_d for each horizon, a delay queue, and running per-modality residual variances."""

    def __init__(self, features, horizons: tuple[int, ...], n_s: int, P: Mapping,
                 modality_slices: tuple[slice, ...]):
        self.f = features
        self.horizons = horizons
        self.n_s = n_s
        self.W = {d: np.zeros((n_s, features.dim)) for d in horizons}
        self.queue: dict[int, deque] = {d: deque() for d in horizons}
        self.queue_pp: dict[int, deque] = {d: deque() for d in horizons}   # phi . phi, in step with queue
        self.eta = float(P["eta"])
        self.delta = float(P["huber_delta"])
        self.var_alpha = 1.0 / float(P["var_tau"])
        self.var_floor = float(P["var_floor"])
        self.slices = modality_slices
        self.var = {d: np.ones(len(modality_slices)) for d in horizons}
        self.updates = {d: 0 for d in horizons}
        self.slice_n = [sl.stop - sl.start for sl in modality_slices]
        self._buf = np.empty((n_s, features.dim))        # the outer-product update, written in place
        self.last_pred: dict[int, np.ndarray] = {}       # the predictions made at the latest step (read-only)

    def predict(self, target_index: int) -> dict[int, np.ndarray]:
        """Queue predictions of s at target_index - 1 + d for every horizon d."""
        phi = self.f.phi()
        pp = phi @ phi                                   # one dot product, reused at every horizon
        out = {}
        for d in self.horizons:
            s_hat = self.W[d] @ phi
            self.queue[d].append((target_index - 1 + d, phi, s_hat))
            self.queue_pp[d].append(pp)
            out[d] = s_hat
        self.last_pred = out
        return out

    def reset_context(self) -> None:
        """Forget short-term context (queued predictions, delay lines or reservoir state); the
        readouts and residual variances are kept. Used when time jumps between segments."""
        for d in self.horizons:
            self.queue[d].clear()
            self.queue_pp[d].clear()
        f = self.f
        if isinstance(f, DelayFeatures):
            f.s_hist = np.zeros_like(f.s_hist)
            f.a_hist = np.zeros_like(f.a_hist)
        else:
            f.z = np.zeros_like(f.z)
            f.s = np.zeros_like(f.s)
        self.last_pred = {}

    def resolve(self, index: int, s: np.ndarray, learn: bool) -> dict[int, np.ndarray]:
        """Release every queued prediction whose target ``index`` has now arrived."""
        errors = {}
        for d in self.horizons:
            q, qpp = self.queue[d], self.queue_pp[d]
            while q and q[0][0] < index:      # targets that can never arrive (e.g. after a reset)
                q.popleft()
                qpp.popleft()
            if q and q[0][0] == index:
                _, phi, s_hat = q.popleft()
                pp = qpp.popleft()
                e = s - s_hat
                if learn:
                    # W += eta * outer(huber(e), phi) / (1 + phi.phi), the same operations in place
                    buf = self._buf
                    np.multiply.outer(huber_grad(e, self.delta), phi, out=buf)
                    np.multiply(self.eta, buf, out=buf)
                    np.divide(buf, 1.0 + pp, out=buf)
                    np.add(self.W[d], buf, out=self.W[d])
                    a = max(self.var_alpha, 1.0 / (self.updates[d] + 1))
                    for k, sl in enumerate(self.slices):
                        self.var[d][k] = (1.0 - a) * self.var[d][k] + a * float(np.add.reduce(e[sl] ** 2) / self.slice_n[k])
                    self.updates[d] += 1
                errors[d] = e
        return errors

    def log_likelihood(self, e: np.ndarray, d: int = 1) -> float:
        ll = 0.0
        for k, sl in enumerate(self.slices):
            v = max(self.var[d][k], self.var_floor)
            n = sl.stop - sl.start
            ll -= 0.5 * (float(np.add.reduce(e[sl] ** 2)) / v + n * (LOG_2PI + np.log(v)))
        return ll

    def standardized_residual(self, e: np.ndarray, d: int = 1) -> float:
        z2 = [np.mean(e[sl] ** 2) / max(self.var[d][k], self.var_floor) for k, sl in enumerate(self.slices)]
        return float(np.sqrt(np.mean(z2)))

    def state_dict(self) -> dict[str, Any]:
        return {"features": self.f.state_dict(), "W": {str(d): w.copy() for d, w in self.W.items()},
                "var": {str(d): v.copy() for d, v in self.var.items()},
                "updates": {str(d): n for d, n in self.updates.items()},
                "queue": {str(d): [[np.array(t), phi.copy(), s_hat.copy()] for t, phi, s_hat in q]
                          for d, q in self.queue.items()}}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.f.load_state_dict(s["features"])
        for d in self.horizons:
            self.W[d] = np.array(s["W"][str(d)], float)
            self.var[d] = np.array(s["var"][str(d)], float)
            self.updates[d] = int(s["updates"][str(d)])
            entries = s["queue"].get(str(d), []) if isinstance(s["queue"], Mapping) else []
            self.queue[d] = deque((int(t), np.array(phi, float), np.array(sh, float)) for t, phi, sh in entries)
            self.queue_pp[d] = deque(e[1] @ e[1] for e in self.queue[d])


BODY_SLICES = (slice(0, N_TOUCH), slice(N_TOUCH, N_TOUCH + N_PROPRIO))


class ForwardModel:
    """The action model and its twin, updated together from the agent's own stream."""

    def __init__(self, cfg, rng: np.random.Generator, n_s: int = N_TOUCH + N_PROPRIO, n_a: int = 8):
        P = cfg.p("predictor")
        self.horizons = tuple(int(h) for h in P["horizons"])
        self.n_a = n_a
        self.efference_copy = cfg.efference_copy
        self.shuffle_lag = 0
        if cfg.efference_shuffle:
            lo, hi = P["shuffle_lag"]
            self.shuffle_lag = int(rng.integers(int(lo), int(hi) + 1))
        self.a_hist = deque([np.zeros(n_a)] * (self.shuffle_lag + 1), maxlen=self.shuffle_lag + 1)
        if cfg.temporal_memory == "delays":
            depth = int(P["delays"])
            feats_a = DelayFeatures(n_s, n_a, depth, True)
            feats_t = DelayFeatures(n_s, n_a, depth, False)
        else:
            R = P["reservoir"]
            W, W_in = make_reservoir(rng, n_s + n_a, R)
            self.reservoir_radius = float(np.max(np.abs(np.linalg.eigvals(W))))
            feats_a = ReservoirFeatures(W, W_in, n_s, R["leak"], True)
            feats_t = ReservoirFeatures(W, W_in, n_s, R["leak"], False)
        self.action = LinearPredictor(feats_a, self.horizons, n_s, P, BODY_SLICES)
        self.twin = LinearPredictor(feats_t, self.horizons, n_s, P, BODY_SLICES)
        self.s_last = np.zeros(n_s)

    def motor_input(self, efference: np.ndarray) -> np.ndarray:
        """What the predictor's action pathway receives: the efference copy, absent, or lag-shuffled."""
        a = np.asarray(efference, float) if self.efference_copy else np.zeros(self.n_a)
        self.a_hist.append(a)
        return self.a_hist[0]

    def cache(self, efference: np.ndarray, index: int) -> None:
        a = self.motor_input(efference)
        self.action.f.push(self.s_last, a)
        self.twin.f.push(self.s_last, a)
        self.action.predict(index + 1)
        self.twin.predict(index + 1)

    def reset_context(self) -> None:
        """Time jumped (a new exposure segment): drop queued predictions and delay lines. The
        efference-shuffle history is kept: its lag is a fixed displacement of the action trace."""
        self.action.reset_context()
        self.twin.reset_context()
        self.s_last = np.zeros_like(self.s_last)

    def observe(self, s: np.ndarray, index: int, learn: bool) -> dict[str, Any]:
        ea = self.action.resolve(index, s, learn)
        et = self.twin.resolve(index, s, learn)
        self.s_last = s
        out: dict[str, Any] = {"err_action": ea, "err_twin": et}
        if 1 in ea and 1 in et:
            out["motor_evidence"] = self.action.log_likelihood(ea[1]) - self.twin.log_likelihood(et[1])
            out["residual"] = self.action.standardized_residual(ea[1])
        return out

    def state_dict(self) -> dict[str, Any]:
        return {"action": self.action.state_dict(), "twin": self.twin.state_dict(),
                "a_hist": [a.copy() for a in self.a_hist], "s_last": self.s_last.copy()}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.action.load_state_dict(s["action"])
        self.twin.load_state_dict(s["twin"])
        self.a_hist = deque((np.array(a, float) for a in s["a_hist"]), maxlen=self.shuffle_lag + 1)
        self.s_last = np.array(s["s_last"], float)
