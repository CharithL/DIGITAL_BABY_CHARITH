"""Environments: womb (soft ellipse), womb_rigid, bed, open.

The body is planar and seen from the front, so a bed is the plane itself: the newborn lies on a
flat rigid support, open above. Full gravity acts normal to the plane and presses the body onto
the support, which resists every in-plane movement with Coulomb friction (``support_friction``
= friction coefficient x normal gravity). In fluid (womb, open) in-plane gravity is weak
(buoyancy-like) and there is no support friction.

``depth`` returns penetration (positive = into the wall) and the normal pointing back into free
space. A patch of the ellipse can be switched off for the omitted-contact intervention.

Contact models (``contact_model``):

* ``collision`` - the S1 world: a roomy, fixed ellipse; stiff soft wall (``wall.soft_k``) whose
  pressure is indentation / ``wall.full_depth``.
* ``continuous`` - a softer wall (``contact.wall_k``, ``contact.full_depth``) that a limb resting
  under its passive tone indents measurably; the ellipse tightens with age (``contact.cramp``),
  and its frame drifts and rotates slowly around the fixed trunk (``set_frame``).
"""
from __future__ import annotations

from typing import Mapping

import numpy as np


class Environment:
    def __init__(self, name: str, P_env: Mapping, P_wall: Mapping,
                 contact_model: str = "collision", P_contact: Mapping | None = None):
        self.name = name
        self.kind = str(P_env["wall"])               # ellipse | none
        self.soft = bool(P_env["soft"])
        self.gravity = float(P_env["gravity"])
        self.support_friction = float(P_env["support_friction"])
        self.damping = np.tile([float(P_env["damping"]["root"]), float(P_env["damping"]["distal"])], 4)
        self.center = np.array(P_wall["ellipse"]["center"], float)
        self.axes = np.array(P_wall["ellipse"]["axes"], float)
        self.continuous = contact_model == "continuous"
        if self.continuous:
            self.k = float(P_contact["wall_k"])
            self.c = float(P_contact["wall_c"])
            self.full_depth = float(P_contact["full_depth"])
            self.cramp_range = tuple(float(v) for v in P_contact["cramp"])
        else:
            self.k = float(P_wall["soft_k"])
            self.c = float(P_wall["soft_c"])
            self.full_depth = float(P_wall["full_depth"])
            self.cramp_range = (1.0, 1.0)
        self.rigid_tol = float(P_wall["rigid_tolerance"])
        self.wall_scale = 1.0                         # birth fades the wall out
        self.cramp = self.cramp_range[0]              # axes scale at the current age
        self.offset = np.zeros(2)                     # wall frame drift (continuous model)
        self.angle = 0.0
        self.patch: tuple[float, float] | None = None   # (centre angle, half width), radians

    @property
    def has_wall(self) -> bool:
        return self.kind == "ellipse" and self.wall_scale > 0.0

    def set_progress(self, progress: float) -> None:
        """Developmental progress in [0, 1] (24 -> 40 weeks): the wall tightens linearly."""
        p = min(max(float(progress), 0.0), 1.0)
        self.cramp = self.cramp_range[0] + (self.cramp_range[1] - self.cramp_range[0]) * p

    def set_frame(self, offset: np.ndarray, angle: float) -> None:
        self.offset = np.asarray(offset, float).copy()
        self.angle = float(angle)

    def depth(self, pts: np.ndarray, rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(pts)
        if not self.has_wall:
            return np.full(n, -np.inf), np.zeros((n, 2))
        axes = self.axes * self.cramp / self.wall_scale
        c, s = np.cos(self.angle), np.sin(self.angle)
        rel = pts - (self.center + self.offset)
        d = np.stack([c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]], 1)   # wall frame
        grad = 2.0 * d / axes ** 2
        gn = np.maximum(np.linalg.norm(grad, axis=1), 1e-9)
        f = np.sum((d / axes) ** 2, axis=1) - 1.0
        depth = f / gn + rad
        if self.patch is not None:
            ang = np.arctan2(d[:, 1] / axes[1], d[:, 0] / axes[0])
            off = np.abs((ang - self.patch[0] + np.pi) % (2 * np.pi) - np.pi)
            depth = np.where(off < self.patch[1], -np.inf, depth)
        nl = -grad / gn[:, None]                                                        # wall frame
        normal = np.stack([c * nl[:, 0] - s * nl[:, 1], s * nl[:, 0] + c * nl[:, 1]], 1)
        return depth, normal

    def pressure(self, depth: np.ndarray) -> np.ndarray:
        if self.soft:
            return np.clip(depth / self.full_depth, 0.0, 1.0)
        return (depth > -self.rigid_tol).astype(float)


def make_environment(name: str, params: Mapping, contact_model: str = "collision") -> Environment:
    return Environment(name, params["environments"][name], params["wall"], contact_model,
                       params.get("contact"))
