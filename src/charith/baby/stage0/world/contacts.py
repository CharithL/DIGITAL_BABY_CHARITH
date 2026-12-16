"""Skin: 48 receptors, pressure from walls, self-contact and external probes.

* Limb receptors sit on the segment axis with ``rho`` equal to the limb radius, so their depth is
  the capsule overlap at that point.
* Head receptors sit on the head's rim. A touching segment makes one contact: its true overlap
  with the head disc, located at the rim point facing it and spread to nearby rim receptors with
  a Gaussian of width ``head_rho``. The same overlap drives the touching limb's own receptors,
  so a hand on the cheek is a double touch and nothing fires before skin meets skin.
* Torso receptors sit on the torso's front, touched by a limb passing over them (receptive radius
  ``torso_rho``).
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
from numpy.core.umath import clip as _clip      # the ufunc np.clip calls, without the wrapper

from ..types import N_TOUCH


def _norm2(v: np.ndarray) -> np.ndarray:
    """Euclidean norm over the last axis of length 2; bit-identical to np.linalg.norm(v, axis=-1)."""
    return np.sqrt(v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1])

# Segment indices: 0 head, 1 torso, then (upper, lower) for left arm, right arm, left leg, right leg.
N_SEG = 10
SEG_LIMB = np.array([-1, -1, 0, 0, 1, 1, 2, 2, 3, 3])
SEG_PART = np.array([-1, -1, 0, 1, 0, 1, 0, 1, 0, 1])
SEG_REGION = np.array([0, 1, 2, 2, 3, 3, 4, 4, 5, 5])


def cross2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def point_segment_distance(p: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Distances (N, M) from points p (N, 2) to segments A-B (M, 2)."""
    AB = B - A
    L2 = np.einsum("mi,mi->m", AB, AB)
    AP = p[:, None, :] - A[None, :, :]
    t = np.einsum("nmi,mi->nm", AP, AB) / np.maximum(L2, 1e-12)
    t = np.where(L2 > 1e-12, _clip(t, 0.0, 1.0), 0.0)
    C = A[None] + t[..., None] * AB[None]
    return _norm2(p[:, None, :] - C)


def segment_segment(P1, Q1, P2, Q2):
    """Closest points between K pairs of segments (Ericson, vectorised; handles points)."""
    d1, d2, r = Q1 - P1, Q2 - P2, P1 - P2
    a, e = (d1 * d1).sum(-1), (d2 * d2).sum(-1)
    f, c, b = (d2 * r).sum(-1), (d1 * r).sum(-1), (d1 * d2).sum(-1)
    eps = 1e-12
    a_ok, e_ok = a > eps, e > eps
    a_safe, e_safe = np.where(a_ok, a, 1.0), np.where(e_ok, e, 1.0)
    denom = a * e - b * b
    s = np.where(denom > eps, _clip((b * f - c * e) / np.where(denom > eps, denom, 1.0), 0, 1), 0.0)
    t = (b * s + f) / e_safe
    s = np.where(t < 0, _clip(-c / a_safe, 0, 1), np.where(t > 1, _clip((b - c) / a_safe, 0, 1), s))
    t = _clip(t, 0.0, 1.0)
    s = np.where(a_ok, np.where(e_ok, s, _clip(-c / a_safe, 0, 1)), 0.0)
    t = np.where(e_ok, np.where(a_ok, t, _clip(f / e_safe, 0, 1)), 0.0)
    C1 = P1 + s[:, None] * d1
    C2 = P2 + t[:, None] * d2
    return C1, C2, _norm2(C1 - C2)


def allowed_pairs() -> np.ndarray:
    """(N_SEG, N_SEG) bool: which segments may touch (jointed neighbours and the trunk excluded)."""
    ok = np.zeros((N_SEG, N_SEG), bool)
    for i in range(N_SEG):
        for j in range(N_SEG):
            if i == j or (SEG_LIMB[i] < 0 and SEG_LIMB[j] < 0):
                continue
            if SEG_LIMB[i] >= 0 and SEG_LIMB[i] == SEG_LIMB[j]:
                continue
            if (i == 1 and SEG_PART[j] == 0) or (j == 1 and SEG_PART[i] == 0):
                continue  # upper arm / thigh is jointed to the torso
            ok[i, j] = True
    return ok


class Skin:
    """Receptor layout in body (unpermuted) order: head 10, torso 6, arms 9+9, legs 7+7."""

    def __init__(self, P: Mapping, head_radius: float, midline_x: float, limb_radius: np.ndarray):
        seg, frac, rho, kind, fixed, region, cheek = [], [], [], [], [], [], []
        for ang in P["head_angles_deg"]:
            seg.append(0); frac.append(float(np.deg2rad(ang))); rho.append(P["head_rho"])
            kind.append(1); fixed.append((0.0, 0.0)); region.append(0)
            cheek.append(ang in tuple(P["cheek_angles_deg"]))
        for dx, y in P["torso_points"]:
            seg.append(1); frac.append(0.0); rho.append(P["torso_rho"])
            kind.append(2); fixed.append((midline_x + dx, y)); region.append(1); cheek.append(False)
        for limb, (up, low) in enumerate([("arm_upper", "arm_lower")] * 2 + [("leg_upper", "leg_lower")] * 2):
            for part, key in ((0, up), (1, low)):
                for fr in P[key]:
                    seg.append(2 + 2 * limb + part); frac.append(float(fr))
                    rho.append(float(limb_radius[limb])); kind.append(0); fixed.append((0.0, 0.0))
                    region.append(2 + limb); cheek.append(False)
        if len(seg) != N_TOUCH:
            raise ValueError(f"skin layout has {len(seg)} receptors, expected {N_TOUCH}")
        self.seg = np.array(seg)
        self.frac = np.array(frac)
        self.rho = np.array(rho)
        self.kind = np.array(kind)            # 0 limb axis, 1 head rim, 2 torso front
        self.fixed = np.array(fixed)
        self.region = np.array(region)
        self.cheek = np.array(cheek)
        self.head_radius = float(head_radius)
        self.full_depth_self = float(P["self_full_depth"])
        self.full_depth_face = self.full_depth_self    # head rim (firm_face_touch sets its own, entry 58)
        self.allowed = allowed_pairs()
        # receptor i may be touched by segment j
        self.touchable = self.allowed[self.seg]
        self.is_head = self.kind == 1
        head_angles = self.frac[self.is_head]
        self._head_unit = np.stack([np.cos(head_angles), np.sin(head_angles)], 1)   # constant rim directions
        # wall depth: limb receptors carry the limb's radius; rim and front receptors sit on the skin
        self.wall_rho = np.where(self.kind == 0, self.rho, 0.0)

    def spread_matrix(self, sigma: float, seg_length: np.ndarray) -> np.ndarray:
        """(48, 48) skin spread in body order: exp(-d^2 / 2 sigma^2) between receptors of the same
        segment, 0 across segments (so never across a joint). d is the distance along the segment
        axis for limbs, the chord between rim points on the head, and the distance between
        points on the torso front."""
        n = len(self.seg)
        d = np.full((n, n), np.inf)
        same = self.seg[:, None] == self.seg[None, :]
        limb = self.kind == 0
        L = np.asarray(seg_length, float)[self.seg]
        d_limb = np.abs(self.frac[:, None] - self.frac[None, :]) * L[:, None]
        d = np.where(same & limb[:, None] & limb[None, :], d_limb, d)
        head = self.kind == 1
        d_head = 2.0 * self.head_radius * np.abs(np.sin((self.frac[:, None] - self.frac[None, :]) / 2.0))
        d = np.where(same & head[:, None] & head[None, :], d_head, d)
        torso = self.kind == 2
        d_torso = np.linalg.norm(self.fixed[:, None, :] - self.fixed[None, :, :], axis=-1)
        d = np.where(same & torso[:, None] & torso[None, :], d_torso, d)
        S = np.exp(-np.minimum(d, 1e6) ** 2 / (2.0 * float(sigma) ** 2))
        S[~same] = 0.0
        np.fill_diagonal(S, 1.0)
        return S

    def positions(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        pos = np.empty((N_TOUCH, 2))
        limb = self.kind == 0
        s = self.seg[limb]
        pos[limb] = A[s] + self.frac[limb, None] * (B[s] - A[s])
        head = self.kind == 1
        pos[head] = A[0] + self.head_radius * self._head_unit
        torso = self.kind == 2
        pos[torso] = self.fixed[torso]
        return pos

    def self_pressure(self, pos: np.ndarray, A: np.ndarray, B: np.ndarray, seg_radius: np.ndarray) -> np.ndarray:
        dist = point_segment_distance(pos, A, B)                     # (48, 10)
        depth = seg_radius[None, :] + self.rho[:, None] - dist
        depth = np.where(self.touchable & ~self.is_head[:, None], depth, -np.inf)
        pressure = _clip(depth.max(axis=1) / self.full_depth_self, 0.0, 1.0)
        pressure[self.is_head] = self._head_pressure(pos[self.is_head], A, B, seg_radius)
        return pressure

    def _head_pressure(self, rim: np.ndarray, A: np.ndarray, B: np.ndarray, seg_radius: np.ndarray) -> np.ndarray:
        centre = A[0]
        limbs = np.flatnonzero(self.allowed[0])
        AB = B[limbs] - A[limbs]
        t = _clip(np.einsum("ij,ij->i", centre - A[limbs], AB) / np.maximum(np.einsum("ij,ij->i", AB, AB), 1e-12), 0, 1)
        q = A[limbs] + t[:, None] * AB                                   # closest axis point to the centre
        d = _norm2(q - centre)
        overlap = self.head_radius + seg_radius[limbs] - d
        hit = overlap > 0
        if not hit.any():
            return np.zeros(len(rim))
        direction = (q[hit] - centre) / np.maximum(d[hit], 1e-9)[:, None]
        contact = centre + self.head_radius * direction                  # rim point facing each limb
        spread = np.exp(-np.sum((rim[:, None, :] - contact[None]) ** 2, axis=-1) / (2 * self.rho[self.is_head][:, None] ** 2))
        level = _clip(overlap[hit] / self.full_depth_face, 0.0, 1.0)
        return (spread * level[None, :]).max(axis=1)
