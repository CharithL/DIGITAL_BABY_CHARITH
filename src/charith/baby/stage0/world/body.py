"""Planar body: head and torso joined rigidly (fixed in the arena), four two-joint limbs.

Joint order: left shoulder, left elbow, right shoulder, right elbow, left hip, left knee,
right hip, right knee. Left limbs mirror the right ones (``mirror = -1``), so one joint angle
describes mirror-symmetric postures. Arms flex counter-clockwise, legs clockwise (``flex``).
Every force becomes joint torque through virtual work: tau_root = m * cross(p - root, F),
tau_distal = flex * m * cross(p - elbow, F) for points on the distal segment.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np

from .contacts import N_SEG, SEG_LIMB, SEG_PART, cross2

LIMB_KIND = ("arm", "arm", "leg", "leg")


class Body:
    def __init__(self, P: Mapping):
        mid = float(P["midline_x"])
        self.midline_x = mid
        self.mirror = np.array([-1.0, 1.0, -1.0, 1.0])
        self.flex = np.array([1.0, 1.0, -1.0, -1.0])
        sh, hp = P["shoulder"], P["hip"]
        self.root = np.array([[mid - sh["dx"], sh["y"]], [mid + sh["dx"], sh["y"]],
                              [mid - hp["dx"], hp["y"]], [mid + hp["dx"], hp["y"]]], float)
        self.L = np.array([P[k]["lengths"] for k in LIMB_KIND], float)            # (4, 2)
        self.limb_radius = np.array([P[k]["radius"] for k in LIMB_KIND], float)   # (4,)
        self.mass = np.array([P[k]["masses"] for k in LIMB_KIND], float)          # (4, 2)
        names = [("shoulder", "elbow") if k == "arm" else ("hip", "knee") for k in LIMB_KIND]
        self.lo = np.array([P["limits"][j][0] for pair in names for j in pair], float)
        self.hi = np.array([P["limits"][j][1] for pair in names for j in pair], float)
        self.rest = np.array([P["rest"][j] for pair in names for j in pair], float)
        tile = lambda block: np.tile([float(block["root"]), float(block["distal"])], 4)
        self.inertia = tile(P["inertia"])
        self.stiffness = tile(P["stiffness"])
        self.joint_damping = tile(P["joint_damping"])
        self.tau_max = tile(P["torque_max"])
        self.head_c = np.array([mid, P["head"]["center_y"]], float)
        self.head_r = float(P["head"]["radius"])
        self.torso_a = np.array([mid, P["torso"]["bottom_y"]], float)
        self.torso_b = np.array([mid, P["torso"]["top_y"]], float)
        self.torso_r = float(P["torso"]["radius"])
        self.seg_radius = np.array([self.head_r, self.torso_r] + [r for r in self.limb_radius for _ in (0, 1)])
        # mass moment of each joint (sum of distal segment mass x lever to its centre, at full
        # extension): scales friction on a support surface
        m1, m2 = self.mass[:, 0], self.mass[:, 1]
        L1, L2 = self.L[:, 0], self.L[:, 1]
        moment = np.empty(8)
        moment[0::2] = m1 * L1 / 2 + m2 * (L1 + L2 / 2)
        moment[1::2] = m2 * L2 / 2
        self.mass_moment = moment
        self.q = self.rest.copy()
        self.v = np.zeros(8)

    # kinematics -----------------------------------------------------------------------
    def kinematics(self, q: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        q = self.q if q is None else q
        phi1, q2 = q[0::2], q[1::2]
        th2 = phi1 + self.flex * q2
        d1 = np.stack([self.mirror * np.cos(phi1), np.sin(phi1)], 1)
        d2 = np.stack([self.mirror * np.cos(th2), np.sin(th2)], 1)
        E = self.root + self.L[:, :1] * d1
        T = E + self.L[:, 1:] * d2
        return E, T

    def segments(self, E: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        A = np.empty((N_SEG, 2))
        B = np.empty((N_SEG, 2))
        A[0] = B[0] = self.head_c
        A[1], B[1] = self.torso_a, self.torso_b
        A[2::2], B[2::2] = self.root, E
        A[3::2], B[3::2] = E, T
        return A, B

    def point_velocity(self, pts: np.ndarray, limb: np.ndarray, part: np.ndarray, E: np.ndarray) -> np.ndarray:
        m = self.mirror[limb]
        perp = lambda d: np.stack([-d[:, 1], d[:, 0]], 1)
        vel = (m * self.v[2 * limb])[:, None] * perp(pts - self.root[limb])
        distal = (part == 1)
        vel += (distal * self.flex[limb] * m * self.v[2 * limb + 1])[:, None] * perp(pts - E[limb])
        return vel

    def torques(self, pts: np.ndarray, F: np.ndarray, limb: np.ndarray, part: np.ndarray, E: np.ndarray) -> np.ndarray:
        """Joint torques of forces F applied at points on limb segments."""
        m = self.mirror[limb]
        t_root = m * cross2(pts - self.root[limb], F)
        t_dist = np.where(part == 1, self.flex[limb] * m * cross2(pts - E[limb], F), 0.0)
        tau = np.empty(8)
        tau[0::2] = np.bincount(limb, t_root, minlength=4)
        tau[1::2] = np.bincount(limb, t_dist, minlength=4)
        return tau

    def joint_gradient(self, pts: np.ndarray, limb: np.ndarray, part: np.ndarray, E: np.ndarray,
                       n: np.ndarray) -> np.ndarray:
        """d(n . p)/dq for each point, restricted to its limb's two joints: (N, 2)."""
        m = self.mirror[limb]
        g_root = m * cross2(pts - self.root[limb], n)
        g_dist = np.where(part == 1, self.flex[limb] * m * cross2(pts - E[limb], n), 0.0)
        return np.stack([g_root, g_dist], 1)

    def gravity_points(self, E: np.ndarray, T: np.ndarray, g: float):
        pts = np.concatenate([(self.root + E) / 2, (E + T) / 2])
        mass = np.concatenate([self.mass[:, 0], self.mass[:, 1]])
        F = np.zeros_like(pts)
        F[:, 1] = -g * mass
        limb = np.tile(np.arange(4), 2)
        part = np.repeat([0, 1], 4)
        return pts, F, limb, part

    def kinetic_energy(self) -> float:
        return float(0.5 * np.sum(self.inertia * self.v ** 2))

    def clamp_limits(self) -> None:
        low, high = self.q < self.lo, self.q > self.hi
        self.q = np.clip(self.q, self.lo, self.hi)
        self.v = np.where(low, np.maximum(self.v, 0.0), np.where(high, np.minimum(self.v, 0.0), self.v))


SAMPLE_FRACTIONS = np.array([0.25, 0.5, 0.75, 1.0])
SAMPLE_SEG = np.repeat(np.arange(2, N_SEG), len(SAMPLE_FRACTIONS))
SAMPLE_FRAC = np.tile(SAMPLE_FRACTIONS, N_SEG - 2)
SAMPLE_LIMB = SEG_LIMB[SAMPLE_SEG]
SAMPLE_PART = SEG_PART[SAMPLE_SEG]
