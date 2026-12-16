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
from numpy.core.umath import clip as _clip      # the ufunc np.clip calls, without the wrapper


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
        self._frame_key: tuple | None = None
        self._frame_val: tuple = ()

    @property
    def has_wall(self) -> bool:
        return self.kind == "ellipse" and self.wall_scale > 0.0

    def set_progress(self, progress: float) -> None:
        """Developmental progress in [0, 1] (24 -> 40 weeks): the wall tightens linearly."""
        p = min(max(float(progress), 0.0), 1.0)
        self.cramp = self.cramp_range[0] + (self.cramp_range[1] - self.cramp_range[0]) * p

    def set_scale(self, scale: float) -> None:
        """Wall scale s(g) of the realistic schedule (``wall_scale``); continuous model only."""
        if self.continuous:
            self.cramp = float(scale)

    def set_frame(self, offset: np.ndarray, angle: float) -> None:
        self.offset = np.asarray(offset, float).copy()
        self.angle = float(angle)

    def _frame(self) -> tuple:
        """Axes, squared axes, centre and rotation of the wall now; recomputed only on change."""
        key = (self.cramp, self.wall_scale, self.angle, self.offset.tobytes())
        if key != self._frame_key:
            axes = self.axes * self.cramp / self.wall_scale
            self._frame_val = (axes, axes ** 2, self.center + self.offset, np.cos(self.angle), np.sin(self.angle))
            self._frame_key = key
        return self._frame_val

    def depth(self, pts: np.ndarray, rad: np.ndarray, normals: bool = True):
        """Penetration depth (and, unless ``normals`` is False, the outward normal) of each point.

        Column-wise arithmetic, bit-identical to the vectorised (n, 2) form it replaced."""
        n = len(pts)
        if not self.has_wall:
            return (np.full(n, -np.inf), np.zeros((n, 2))) if normals else np.full(n, -np.inf)
        axes, axes2, centre, c, s = self._frame()
        rel = pts - centre
        r0, r1 = rel[:, 0], rel[:, 1]
        d0 = c * r0 + s * r1                                                             # wall frame
        d1 = -s * r0 + c * r1
        g0 = 2.0 * d0 / axes2[0]
        g1 = 2.0 * d1 / axes2[1]
        gn = np.maximum(np.sqrt(g0 * g0 + g1 * g1), 1e-9)
        e0, e1 = d0 / axes[0], d1 / axes[1]
        f = (e0 * e0 + e1 * e1) - 1.0
        depth = f / gn + rad
        if self.patch is not None:
            ang = np.arctan2(d1 / axes[1], d0 / axes[0])
            off = np.abs((ang - self.patch[0] + np.pi) % (2 * np.pi) - np.pi)
            depth = np.where(off < self.patch[1], -np.inf, depth)
        if not normals:
            return depth
        n0, n1 = -g0 / gn, -g1 / gn                                                      # wall frame
        normal = np.empty((n, 2))
        normal[:, 0] = c * n0 - s * n1
        normal[:, 1] = s * n0 + c * n1
        return depth, normal

    def pressure(self, depth: np.ndarray) -> np.ndarray:
        if self.soft:
            return _clip(depth / self.full_depth, 0.0, 1.0)
        return (depth > -self.rigid_tol).astype(float)


def wall_scale(week: float, P_space: Mapping) -> float:
    """Wall scale s(g) (change log 35): the cube root of (fluid + fetus) / fetus volume, each
    interpolated piecewise linearly in gestational week, mapped linearly so s(24) and s(40) take
    the declared end values (1.0, the S1 room, and 0.92, the fitted end, entry 24)."""
    def ratio(g: float) -> float:
        fluid = float(np.interp(g, P_space["fluid"]["weeks"], P_space["fluid"]["litres"]))
        fetus = float(np.interp(g, P_space["fetus"]["weeks"], P_space["fetus"]["litres"]))
        return ((fluid + fetus) / fetus) ** (1.0 / 3.0)
    s0, s1 = (float(v) for v in P_space["scale"])
    r0, r1 = ratio(24.0), ratio(40.0)
    return s0 + (ratio(float(week)) - r0) * (s1 - s0) / (r1 - r0)


def tightness(week: float, P_space: Mapping) -> float:
    """0 at 24 weeks, 1 at 40 weeks: how far the womb has tightened, from s(g)."""
    s0, s1 = (float(v) for v in P_space["scale"])
    return (s0 - wall_scale(week, P_space)) / (s0 - s1)


def make_environment(name: str, params: Mapping, contact_model: str = "collision") -> Environment:
    return Environment(name, params["environments"][name], params["wall"], contact_model,
                       params.get("contact"))
