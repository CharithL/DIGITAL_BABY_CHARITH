"""Environments: womb (soft ellipse), womb_rigid, bed, open.

The body is planar and seen from the front, so a bed is the plane itself: the newborn lies on a
flat rigid support, open above. Full gravity acts normal to the plane and presses the body onto
the support, which resists every in-plane movement with Coulomb friction (``support_friction``
= friction coefficient x normal gravity). In fluid (womb, open) in-plane gravity is weak
(buoyancy-like) and there is no support friction.

``depth`` returns penetration (positive = into the wall) and the normal pointing back into free
space. A patch of the ellipse can be switched off for the omitted-contact intervention.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np


class Environment:
    def __init__(self, name: str, P_env: Mapping, P_wall: Mapping):
        self.name = name
        self.kind = str(P_env["wall"])               # ellipse | none
        self.soft = bool(P_env["soft"])
        self.gravity = float(P_env["gravity"])
        self.support_friction = float(P_env["support_friction"])
        self.damping = np.tile([float(P_env["damping"]["root"]), float(P_env["damping"]["distal"])], 4)
        self.center = np.array(P_wall["ellipse"]["center"], float)
        self.axes = np.array(P_wall["ellipse"]["axes"], float)
        self.k = float(P_wall["soft_k"])
        self.c = float(P_wall["soft_c"])
        self.full_depth = float(P_wall["full_depth"])
        self.rigid_tol = float(P_wall["rigid_tolerance"])
        self.wall_scale = 1.0                         # birth fades the wall out
        self.patch: tuple[float, float] | None = None   # (centre angle, half width), radians

    @property
    def has_wall(self) -> bool:
        return self.kind == "ellipse" and self.wall_scale > 0.0

    def depth(self, pts: np.ndarray, rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(pts)
        if not self.has_wall:
            return np.full(n, -np.inf), np.zeros((n, 2))
        axes = self.axes / self.wall_scale
        d = pts - self.center
        grad = 2.0 * d / axes ** 2
        gn = np.maximum(np.linalg.norm(grad, axis=1), 1e-9)
        f = np.sum((d / axes) ** 2, axis=1) - 1.0
        depth = f / gn + rad
        if self.patch is not None:
            ang = np.arctan2(d[:, 1] / axes[1], d[:, 0] / axes[0])
            off = np.abs((ang - self.patch[0] + np.pi) % (2 * np.pi) - np.pi)
            depth = np.where(off < self.patch[1], -np.inf, depth)
        return depth, -grad / gn[:, None]

    def pressure(self, depth: np.ndarray) -> np.ndarray:
        if self.soft:
            return np.clip(depth / self.full_depth, 0.0, 1.0)
        return (depth > -self.rigid_tol).astype(float)


def make_environment(name: str, params: Mapping) -> Environment:
    return Environment(name, params["environments"][name], params["wall"])
