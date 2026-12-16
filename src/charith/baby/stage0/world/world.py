"""World facade: body + environment + skin + proprioception (+ sound, vision and birth later).

``step(cmd)`` integrates the body with ``substeps`` semi-implicit Euler substeps. Soft walls and
skin are penalty springs; rigid surfaces are constraints (projection plus inelastic velocity).
Observations carry touch at the current state and proprioception from ``delay_steps`` earlier.

With ``contact_model: continuous`` (S1 revision) the world also

* tightens the womb with developmental progress ``t / total_steps`` (``contact.cramp``);
* drifts the wall frame (centre and rotation) around the fixed trunk, and the out-of-plane wall
  on the back (indentation, roll, pitch), as slow Ornstein-Uhlenbeck processes;
* presses the 6 torso receptors (the trunk surface against the out-of-plane wall: back and
  buttocks) in the womb, and with the mattress's constant indentation in bed;
* spreads pressure over neighbouring receptors of the same segment before the threshold.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Mapping

import numpy as np
from numpy.core.umath import clip as _clip      # the ufunc np.clip calls, without the wrapper

from ..config import Stage0Config
from ..seeds import SeedTree, rng_state, set_rng_state
from ..types import (AUDIO_FRAME, N_JOINTS, N_PROPRIO, N_TOUCH, VISUAL_SHAPE, MotorCommand,
                     Observation, ReflexWiring, Truth)
from .body import SAMPLE_FRAC, SAMPLE_LIMB, SAMPLE_PART, SAMPLE_SEG, Body
from .contacts import SEG_LIMB, SEG_PART, Skin, point_segment_distance, segment_segment
from .womb import make_environment, tightness, wall_scale

_SAMPLE_FRAC_COL = SAMPLE_FRAC[:, None]

INTERVENTION_KINDS = ("passive_displacement", "delayed_feedback", "omitted_contact", "external_touch",
                      "external_touch_during_movement")
TOUCH_KINDS = ("external_touch", "external_touch_during_movement")


class World:
    def __init__(self, cfg: Stage0Config, seeds: SeedTree):
        self.cfg = cfg
        P = cfg.params
        self.body = Body(P["body"])
        self.env = make_environment(cfg.environment, P, cfg.contact_model)
        self.skin = Skin(P["skin"], self.body.head_r, self.body.midline_x, self.body.limb_radius)
        if cfg.firm_face_touch:                  # entry 58: a hand on the face indents it to face_full_depth
            self.skin.full_depth_face = float(P["skin"]["face_full_depth"])
        self.total_steps = int(cfg.total_steps)
        self.continuous = cfg.contact_model == "continuous"
        self.spread = None
        self.back_mode = None
        self.head_wall = False
        self.drift = np.zeros(6)          # wall offset x, y, wall angle, back depth, roll, pitch
        self.drift_ou = np.zeros(6)       # the Ornstein-Uhlenbeck stage before the low-pass
        if self.continuous:
            Pc = P["contact"]
            seg_len = np.concatenate([[0.0, 0.0], self.body.L.reshape(-1)])
            self.spread = self.skin.spread_matrix(float(Pc["spread"]), seg_len)
            dr, bk = Pc["drift"], Pc["back"]
            self.drift_phi = float(np.exp(-1.0 / float(dr["tau_steps"])))
            self.drift_smooth = 1.0 / float(dr["smooth_steps"])   # second, low-pass stage: smooth paths
            self.drift_sd = np.array([dr["offset_sd"], dr["offset_sd"], dr["angle_sd"],
                                      bk["depth_sd"], bk["tilt_sd"], bk["tilt_sd"]], float)
            self.back_depth = tuple(float(v) for v in bk["depth"])
            self.bed_back_depth = float(bk["bed_depth"])
            self.back_mode = {"womb": "wall", "womb_rigid": "wall", "bed": "mattress"}.get(cfg.environment)
            self.torso = self.skin.kind == 2
            xy = self.skin.fixed[self.torso]
            self.torso_rel = xy - xy.mean(axis=0)
            # entry 58: the back of the head (the rim receptors that are not the cheeks) lies on the
            # out-of-plane womb wall with the back's indentation, under its own drift
            self.head_wall = bool(cfg.head_wall) and self.back_mode == "wall"
            self.occiput = self.skin.is_head & ~self.skin.cheek
            self.occiput_rel = self.skin.head_radius * self.skin._head_unit[~self.skin.cheek[self.skin.is_head]]
            self._rng_head = seeds.child("head_wall") if self.head_wall else None
            self.head_ou = np.zeros(3)
            self.head_drift = np.zeros(3)
            # wall indentation is detected at dense points along each limb segment (an elbow can
            # rest on the wall between two receptors) and spreads to the receptors of that segment
            fr = np.linspace(0.0, 1.0, int(Pc["wall_points"]))
            self.wall_pt_seg = np.repeat(np.arange(2, len(seg_len)), len(fr))
            self.wall_pt_frac = np.tile(fr, len(seg_len) - 2)
            self.wall_pt_rad = self.body.seg_radius[self.wall_pt_seg]
            self.limb_receptor = self.skin.kind == 0
            same = self.skin.seg[:, None] == self.wall_pt_seg[None, :]
            d = np.abs(self.skin.frac[:, None] - self.wall_pt_frac[None, :]) * seg_len[self.wall_pt_seg][None, :]
            sig = float(Pc["spread"])
            self.wall_spread = np.where(same & self.limb_receptor[:, None], np.exp(-d ** 2 / (2.0 * sig * sig)), 0.0)
            self._wall_rad_all = np.concatenate([self.skin.wall_rho, self.wall_pt_rad])
        self.dt = cfg.dt_ms / 1000.0
        self.substeps = int(P["world"]["substeps"])
        self.settle_steps = int(P["world"]["settle_steps"])
        self.self_contact = cfg.self_contact
        self.self_k = float(P["skin"]["self_k"])
        self.self_c = float(P["skin"]["self_c"])
        self.touch_threshold = float(P["skin"]["threshold"])
        self.friction_eps = float(P["world"]["friction_eps"])
        ok = np.argwhere(np.triu(self.skin.allowed))
        self._pair_i, self._pair_j = ok[:, 0], ok[:, 1]
        self._pair_rr = self.body.seg_radius[self._pair_i] + self.body.seg_radius[self._pair_j]
        self._sample_rad = self.body.seg_radius[SAMPLE_SEG]
        self._rng_layout = seeds.child("layout")
        self._rng_noise = seeds.child("proprio_noise")
        self._rng_events = seeds.child("events")
        self._rng_drift = seeds.child("drift")
        self.perm = self._rng_layout.permutation(N_TOUCH)     # channel i <- receptor perm[i]
        self.receptor_region = self.skin.region[self.perm]
        pp = P["proprio"]
        self.proprio_enabled = bool(pp["enabled"])
        self.noise_sd = float(pp["noise_sd"])
        self.vel_scale = float(pp["velocity_scale"])
        self.delay = int(pp["delay_steps"])
        self.pair_offset = 0
        if cfg.pairing_shuffle:
            lo, hi = pp["pairing_shuffle_offset"]
            self.pair_offset = int(self._rng_layout.integers(int(lo), int(hi) + 1))
        self.t = 0
        self.ext_torque = np.zeros(N_JOINTS)
        self._last_torque = np.zeros(N_JOINTS)
        self._proprio_hist: deque[np.ndarray] = deque(maxlen=self.delay + self.pair_offset + 1)
        self._sense_hist: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=int(P["world"]["max_sensory_delay"]) + 1)
        self.interventions: list[dict[str, Any]] = []
        self._last_pressure = np.zeros((3, N_TOUCH))
        self._init_revision2(cfg, seeds)

    # revision 2: developmental and maternal time, space, breathing, maternal day, adaptation ----
    def _init_revision2(self, cfg: Stage0Config, seeds: SeedTree) -> None:
        P = cfg.params
        dt = cfg.dt_ms / 1000.0
        self.ladder = cfg.exposure != "legacy"
        self.realistic = cfg.schedule == "realistic"
        self.dev_age, self.hour = 0.0, 0.0
        self.age_rate = dt / (7 * 24 * 3600.0 * 16)
        self.hour_rate = dt / 3600.0
        self.time_s = 0.0                                  # seconds of experience (rhythm phases)
        self.dt_s = dt
        self.space = P["space"] if self.realistic else None
        self.settle_segment = int(P["exposure"]["settle_steps"]) if self.ladder else 0
        self.breathing = None
        if cfg.breathing_movements and self.back_mode is not None:
            B = P["breathing"]
            self.breathing = {"start_age": (float(B["start_week"]) - 24.0) / 16.0,
                              "on": float(B["on_min"]) * 60.0 / dt, "off": float(B["off_min"]) * 60.0 / dt,
                              "hz": float(B["rate_hz"]), "amp": float(B["amplitude"])}
        self._rng_breathing = seeds.child("breathing")
        self.breath_on, self.breath_left, self.breath_signal = False, 0, 0.0
        self.maternal = None
        if cfg.maternal_day:
            M = P["maternal"]
            on = float(M["walk_on_min"]) * 60.0 / dt
            share = float(M["walk_share"])
            self.maternal = {"day": tuple(float(h) for h in M["day_hours"]), "walk_on": on,
                             "walk_off": on * (1.0 - share) / share, "hz": float(M["walk_hz"]),
                             "amp": float(M["walk_amplitude"]), "shift": float(M["night_shift"])}
        self._rng_walk = seeds.child("walking")
        self.walk_on, self.walk_left = False, 0
        self.rock = np.zeros(2)
        self.adapt = None
        if cfg.receptor_adaptation:
            A = P["adaptation"]
            self.adapt = {"tau": float(A["tau_steps"]), "sustained": float(A["sustained"]),
                          "slow_tau": float(A["slow_tau_steps"]) if cfg.receptor_slow_adaptation else None}
        self.adapt_state = np.zeros(N_TOUCH)               # body order
        self.slow_state = np.zeros(N_TOUCH)                # body order; entry 48 (slow baseline)
        self.receptor_output = np.zeros(N_TOUCH)           # channel order, after the threshold
        self.delays = None
        if cfg.touch_timing_shuffle:
            T = P["timing_shuffle"]
            L = int(T["L"])
            lo, hi = (int(v) for v in T["span"])
            self.delays = seeds.child("timing_shuffle").integers(lo * L, hi * L + 1, N_TOUCH)
            self._touch_ring = np.zeros((hi * L + 1, N_TOUCH))
            self._ring_pos = 0
            self._ring_pushes = 0                          # outputs written since reset (prefill check)
        self.head_forearms = np.array([3, 5])             # lower-arm segments against the head (segment 0)

    def _in_day(self) -> bool:
        lo, hi = self.maternal["day"]
        return lo <= self.hour % 24.0 < hi

    def _update_space(self) -> None:
        if self.space is not None:
            self.env.set_scale(wall_scale(24.0 + 16.0 * self.dev_age, self.space))
        else:
            self.env.set_progress(self._progress())

    def _advance_rhythms(self) -> None:
        """Breathing (from 28 weeks) and walking (by day): on/off episodes plus the rhythm itself."""
        if self.breathing is not None:
            B = self.breathing
            if self.dev_age < B["start_age"]:
                self.breath_on, self.breath_signal = False, 0.0
            else:
                if self.breath_left <= 0:
                    self.breath_on = not self.breath_on
                    mean = B["on"] if self.breath_on else B["off"]
                    self.breath_left = max(1, int(round(self._rng_breathing.exponential(mean))))
                self.breath_left -= 1
                self.breath_signal = (B["amp"] * float(np.sin(2.0 * np.pi * B["hz"] * self.time_s))
                                      if self.breath_on else 0.0)
        if self.maternal is not None:
            M = self.maternal
            if not self._in_day():
                self.walk_on, self.walk_left = False, 0
            else:
                if self.walk_left <= 0:
                    self.walk_on = not self.walk_on
                    mean = M["walk_on"] if self.walk_on else M["walk_off"]
                    self.walk_left = max(1, int(round(self._rng_walk.exponential(mean))))
                self.walk_left -= 1
            if self.walk_on:                               # rock along the wall's long (y) axis
                a = self.drift[2]
                self.rock = M["amp"] * float(np.sin(2.0 * np.pi * M["hz"] * self.time_s)) * np.array([-np.sin(a), np.cos(a)])
            else:
                self.rock = np.zeros(2)

    def _frame_offset(self) -> np.ndarray:
        off = self.drift[:2] + self.rock
        if self.maternal is not None and not self._in_day():
            off = off + np.array([self.maternal["shift"], 0.0])    # left side at night
        return off

    def _stationary_episode(self, rng: np.random.Generator, on_mean: float, off_mean: float) -> tuple[bool, int]:
        on = bool(rng.random() < on_mean / (on_mean + off_mean))
        return on, max(1, int(round(rng.exponential(on_mean if on else off_mean))))

    def begin_segment(self, age: float, hour: float) -> None:
        """Jump to a new segment (exposure ladder): age and hour jump, slow world processes are
        redrawn from their stationary distributions, and the body settles unobserved (motor silent)
        into the new configuration. The body is not reset."""
        self.dev_age, self.hour = float(age), float(hour) % 24.0
        if self.continuous:                                # OU drift: a stationary draw
            self.drift_ou = self.drift_sd * self._rng_drift.normal(size=6)
            self.drift = self.drift_ou.copy()
            if self.head_wall:
                self.head_ou = self.drift_sd[3:] * self._rng_head.normal(size=3)
                self.head_drift = self.head_ou.copy()
        if self.breathing is not None and self.dev_age >= self.breathing["start_age"]:
            self.breath_on, self.breath_left = self._stationary_episode(self._rng_breathing, self.breathing["on"], self.breathing["off"])
        else:
            self.breath_on, self.breath_left = False, 0
        if self.maternal is not None and self._in_day():
            self.walk_on, self.walk_left = self._stationary_episode(self._rng_walk, self.maternal["walk_on"], self.maternal["walk_off"])
        else:
            self.walk_on, self.walk_left = False, 0
        self.rock = np.zeros(2)
        self.breath_signal = 0.0
        self._update_space()
        if self.continuous:
            self.env.set_frame(self._frame_offset(), self.drift[2])
        h = self.dt / self.substeps
        for _ in range(self.settle_segment):
            for _ in range(self.substeps):
                self._substep(np.zeros(N_JOINTS), h)
        p0 = self._true_proprio()
        self._proprio_hist.extend([p0] * self._proprio_hist.maxlen)
        self._sense_hist.clear()
        raw = self._pressures(raw=True)
        self.adapt_state = _clip(raw.max(axis=0), 0.0, 1.0)      # adapted to the present
        self.slow_state = self.adapt_state.copy()                # slow baseline too (entry 48)
        # The timing-shuffle delay line is not refilled: each channel is the experienced output
        # stream shifted by its fixed delay, across segment boundaries too, so its own statistics
        # are kept even when a delay is longer than a segment.

    # proprioception -------------------------------------------------------------------
    def _true_proprio(self) -> np.ndarray:
        b = self.body
        ang = 2.0 * (b.q - b.lo) / (b.hi - b.lo) - 1.0
        vel = _clip(b.v / self.vel_scale, -1.0, 1.0)
        return np.concatenate([ang, vel])

    def _emit_proprio(self) -> np.ndarray:
        clean = self._proprio_hist[0] if self.proprio_enabled else np.zeros(N_PROPRIO)
        return _clip(clean + self._rng_noise.normal(0.0, self.noise_sd, N_PROPRIO), -1.0, 1.0)

    # physics --------------------------------------------------------------------------
    def _contact_candidates(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Segment pairs that might overlap (a conservative bounding-circle test).

        A pair can only overlap if the distance of the segment midpoints, less both half-lengths,
        is within the sum of their radii; pairs ruled out here have no contact, so skipping them
        leaves every result bit-identical."""
        mid = (A + B) * 0.5
        half = 0.5 * np.sqrt(((B - A) ** 2).sum(-1))
        gap = np.sqrt(((mid[self._pair_i] - mid[self._pair_j]) ** 2).sum(-1)) - half[self._pair_i] - half[self._pair_j]
        return gap <= self._pair_rr + 1e-6

    def _substep(self, tau_cmd: np.ndarray, h: float) -> None:
        b, env = self.body, self.env
        E, T, A, B = b.geometry()
        pts_l, F_l, limb_l, part_l = [], [], [], []
        gp, gF, gl, gpart = b.gravity_points(E, T, env.gravity)
        pts_l.append(gp); F_l.append(gF); limb_l.append(gl); part_l.append(gpart)
        if env.has_wall and env.soft:
            As = A[SAMPLE_SEG]
            sp = As + _SAMPLE_FRAC_COL * (B[SAMPLE_SEG] - As)
            depth, normal = env.depth(sp, self._sample_rad)
            hit = depth > 0
            if hit.any():
                p, n, d = sp[hit], normal[hit], depth[hit]
                vn = np.sum(b.point_velocity(p, SAMPLE_LIMB[hit], SAMPLE_PART[hit], E) * n, axis=1)
                mag = np.maximum(env.k * d - env.c * vn, 0.0)
                pts_l.append(p); F_l.append(mag[:, None] * n)
                limb_l.append(SAMPLE_LIMB[hit]); part_l.append(SAMPLE_PART[hit])
        cand = self._contact_candidates(A, B) if self.self_contact else None
        if cand is not None and cand.any():
            i, j = self._pair_i[cand], self._pair_j[cand]
            Ci, Cj, dist = segment_segment(A[i], B[i], A[j], B[j])
            over = b.seg_radius[i] + b.seg_radius[j] - dist
            hit = over > 0
            if hit.any():
                i, j, Ci, Cj, dist, over = i[hit], j[hit], Ci[hit], Cj[hit], dist[hit], over[hit]
                n = (Ci - Cj) / np.maximum(dist, 1e-9)[:, None]
                n[dist < 1e-9] = (1.0, 0.0)
                vi = np.zeros_like(Ci)
                vj = np.zeros_like(Cj)
                li, lj = SEG_LIMB[i], SEG_LIMB[j]
                mi, mj = li >= 0, lj >= 0
                if mi.any():
                    vi[mi] = b.point_velocity(Ci[mi], li[mi], SEG_PART[i][mi], E)
                if mj.any():
                    vj[mj] = b.point_velocity(Cj[mj], lj[mj], SEG_PART[j][mj], E)
                vn = np.sum((vi - vj) * n, axis=1)
                F = np.maximum(self.self_k * over - self.self_c * vn, 0.0)[:, None] * n
                if mi.any():
                    pts_l.append(Ci[mi]); F_l.append(F[mi]); limb_l.append(li[mi]); part_l.append(SEG_PART[i][mi])
                if mj.any():
                    pts_l.append(Cj[mj]); F_l.append(-F[mj]); limb_l.append(lj[mj]); part_l.append(SEG_PART[j][mj])
        tau_contact = b.torques(np.concatenate(pts_l), np.concatenate(F_l),
                                np.concatenate(limb_l), np.concatenate(part_l), E)
        tau = (tau_cmd + self.ext_torque + tau_contact - b.stiffness * (b.q - b.rest)
               - (b.joint_damping + env.damping) * b.v)
        v_free = b.v + h * tau / b.inertia
        if env.support_friction > 0:
            # smooth Coulomb friction against the support, integrated implicitly (stable)
            c_f = env.support_friction * b.mass_moment / np.sqrt(b.v ** 2 + self.friction_eps ** 2)
            v_free = v_free / (1.0 + h * c_f / b.inertia)
        b.v = v_free
        b.q = b.q + h * b.v
        b.clamp_limits()
        if env.has_wall and not env.soft:
            self._project_rigid()

    def _project_rigid(self) -> None:
        b, env = self.body, self.env
        E, T, A, B = b.geometry()
        sp = A[SAMPLE_SEG] + SAMPLE_FRAC[:, None] * (B[SAMPLE_SEG] - A[SAMPLE_SEG])
        depth, normal = env.depth(sp, b.seg_radius[SAMPLE_SEG])
        if not np.any(depth > 0):
            return
        for limb in range(4):
            idx = np.flatnonzero((SAMPLE_LIMB == limb) & (depth > 0))
            if idx.size == 0:
                continue
            k = idx[np.argmax(depth[idx])]
            g = b.joint_gradient(sp[k:k + 1], SAMPLE_LIMB[k:k + 1], SAMPLE_PART[k:k + 1], E, normal[k:k + 1])[0]
            gg = float(g @ g)
            if gg < 1e-12:
                continue
            js = slice(2 * limb, 2 * limb + 2)
            b.q[js] += g * depth[k] / gg
            vn = float(g @ b.v[js])
            if vn < 0:
                b.v[js] -= g * vn / gg
        b.clamp_limits()

    # sensing ----------------------------------------------------------------------------
    def _pressures(self, raw: bool = False) -> np.ndarray:
        """(3, 48) pressure by source (wall, self, external), body order; ``raw``: before the threshold."""
        b, env = self.body, self.env
        E, T, A, B = b.geometry()
        pos = self.skin.positions(A, B)
        out = np.zeros((3, N_TOUCH))
        dp = None
        if env.has_wall:
            if self.spread is not None:                 # receptors and dense limb points, one call
                s = self.wall_pt_seg
                pts = A[s] + self.wall_pt_frac[:, None] * (B[s] - A[s])
                dd = env.depth(np.concatenate([pos, pts]), self._wall_rad_all, normals=False)
                depth, dp = dd[:N_TOUCH], dd[N_TOUCH:]
            else:
                depth = env.depth(pos, self.skin.wall_rho, normals=False)
            out[0] = env.pressure(depth)
        if self.back_mode is not None:
            out[0, self.torso] = np.maximum(out[0, self.torso], self._back_pressure())
        if self.head_wall:
            out[0, self.occiput] = np.maximum(out[0, self.occiput], self._head_pressure())
        if self.self_contact:
            out[1] = self.skin.self_pressure(pos, A, B, b.seg_radius)
        for iv in self.interventions:
            if iv["kind"] in TOUCH_KINDS:
                d = np.linalg.norm(pos - pos[iv["receptor"]], axis=1)
                if "patch" in iv:        # matched to self-touch: the k receptors nearest the centre
                    idx = np.argsort(d, kind="stable")[:max(int(iv["patch"]), 1)]
                    out[2, idx] = np.maximum(out[2, idx], float(iv["pressure"]))
                else:
                    r = float(iv["radius"])
                    out[2] = np.maximum(out[2], float(iv["pressure"]) * np.clip(1.0 - (d / r) ** 2, 0.0, 1.0))
        if self.spread is not None:                     # skin mechanics: spread within a segment
            limb_wall = out[0] * self.limb_receptor
            if env.has_wall:
                limb_wall = np.maximum(limb_wall, (self.wall_spread * env.pressure(dp)[None, :]).max(axis=1))
            out = (self.spread[None, :, :] * out[:, None, :]).max(axis=2)
            out[0] = np.where(self.limb_receptor, limb_wall, out[0])   # limb wall: spread once, from the points
            if env.has_wall and not env.soft:           # rigid: 1 on contact, over the spread patch
                out[0] = (out[0] >= 0.5).astype(float)
        if raw:
            return out
        return np.where(out >= self.touch_threshold, out, 0.0)

    def _progress(self) -> float:
        if self.ladder:
            return min(max(self.dev_age, 0.0), 1.0)
        return min(self.t / max(self.total_steps, 1), 1.0)

    def _back_pressure(self) -> np.ndarray:
        """Out-of-plane contact on the torso receptors: the drifting womb wall, or the mattress.
        Breathing (from 28 weeks) moves the indentation by +-amplitude in both."""
        if self.back_mode == "mattress":
            depth = np.full(len(self.torso_rel), self.bed_back_depth)
            if self.breathing is not None:
                depth = depth + self.breath_signal
            return np.clip(depth / self.env.full_depth, 0.0, 1.0)
        lo, hi = self.back_depth
        dz, roll, pitch = self.drift[3:]
        tight = tightness(24.0 + 16.0 * self.dev_age, self.space) if self.space is not None else self._progress()
        d = lo + (hi - lo) * tight + dz + roll * self.torso_rel[:, 0] + pitch * self.torso_rel[:, 1]
        if self.breathing is not None:
            d = d + self.breath_signal
        return self.env.pressure(d)

    def _head_pressure(self) -> np.ndarray:
        """Out-of-plane wall on the back of the head (entry 58): the back's indentation schedule and
        drift statistics, its own drift path, no breathing."""
        lo, hi = self.back_depth
        dz, roll, pitch = self.head_drift
        tight = tightness(24.0 + 16.0 * self.dev_age, self.space) if self.space is not None else self._progress()
        d = lo + (hi - lo) * tight + dz + roll * self.occiput_rel[:, 0] + pitch * self.occiput_rel[:, 1]
        return self.env.pressure(d)

    def _advance_drift(self) -> None:
        if not self.continuous:
            return
        if self.head_wall:
            phi = self.drift_phi
            sd = self.drift_sd[3:]
            self.head_ou = phi * self.head_ou + sd * np.sqrt(1.0 - phi * phi) * self._rng_head.normal(size=3)
            self.head_drift = self.head_drift + self.drift_smooth * (self.head_ou - self.head_drift)
        phi = self.drift_phi
        self.drift_ou = phi * self.drift_ou + self.drift_sd * np.sqrt(1.0 - phi * phi) * self._rng_drift.normal(size=6)
        self.drift = self.drift + self.drift_smooth * (self.drift_ou - self.drift)
        if self.maternal is not None:
            self.env.set_frame(self._frame_offset(), self.drift[2])
        else:
            self.env.set_frame(self.drift[:2], self.drift[2])

    def _receptor_output(self, p: np.ndarray, update: bool) -> np.ndarray:
        """Receptor output (body order) from physical pressure ``p`` before the threshold.

        With ``receptor_adaptation`` (change log 36): a <- a + (p - a) / tau, then
        r = clip(|p - a| + sustained * min(p, a), 0, 1); the 0.05 threshold follows.
        With ``receptor_slow_adaptation`` (change log 48) a slow baseline b <- b + (p - b) / slow_tau
        follows the pressure too, and only the sustained pressure above it is signalled:
        r = clip(|p - a| + sustained * max(min(p, a) - b, 0), 0, 1)."""
        if self.adapt is not None:
            a = self.adapt_state
            slow_tau = self.adapt["slow_tau"]
            b = self.slow_state
            if update:
                a = a + (p - a) / self.adapt["tau"]
                self.adapt_state = a
                if slow_tau is not None:
                    b = b + (p - b) / slow_tau
                    self.slow_state = b
            held = np.minimum(p, a)
            if slow_tau is not None:
                held = np.maximum(held - b, 0.0)
            p = _clip(np.abs(p - a) + self.adapt["sustained"] * held, 0.0, 1.0)
        return np.where(p >= self.touch_threshold, p, 0.0)

    def _hand_head(self) -> tuple[bool, float]:
        """Forearm-head overlap (anticipation events) and the smallest forearm-head surface gap."""
        E, T, A, B = self.body.geometry()
        d = point_segment_distance(A[0:1], A[self.head_forearms], B[self.head_forearms])[0]
        gap = d - (self.body.head_r + self.body.seg_radius[self.head_forearms])
        g = float(gap.min())
        return g < 0.0, g

    def _emit(self, advance: bool = False) -> tuple[Observation, Truth]:
        raw = self._pressures(raw=True)
        pressure = np.where(raw >= self.touch_threshold, raw, 0.0)     # physical contact (Truth)
        self._last_pressure = pressure
        total = _clip(pressure.max(axis=0), 0.0, 1.0)
        source = np.where(total > 0, pressure.argmax(axis=0) + 1, 0)
        if self.adapt is not None:
            out = self._receptor_output(_clip(raw.max(axis=0), 0.0, 1.0), update=advance)
        else:
            out = total
        touch = out[self.perm]
        self.receptor_output = touch
        if self.delays is not None:                         # each channel through its own fixed delay
            if advance:
                self._ring_pos = (self._ring_pos + 1) % len(self._touch_ring)
                self._touch_ring[self._ring_pos] = touch
                self._ring_pushes += 1
            idx = (self._ring_pos - self.delays) % len(self._touch_ring)
            touch = self._touch_ring[idx, np.arange(N_TOUCH)]
        proprio = self._emit_proprio()
        if advance:
            self._sense_hist.append((touch, proprio))
            k = max((int(iv["delay"]) for iv in self.interventions if iv["kind"] == "delayed_feedback"), default=0)
            if k > 0:
                touch, proprio = self._sense_hist[max(0, len(self._sense_hist) - 1 - k)]
        obs = Observation(self.t, touch, proprio, np.zeros(AUDIO_FRAME), np.zeros(VISUAL_SHAPE))
        extra = {"q": self.body.q.copy(), "v": self.body.v.copy(), "torque": self._last_torque.copy(),
                 "pressure": total[self.perm].copy()}              # true current pressure, channel order
        if self.ladder:
            hh, gap = self._hand_head()
            extra.update({"age": self.dev_age, "hour": self.hour, "week": 24.0 + 16.0 * self.dev_age,
                          "breathing": self.breath_on, "breath_signal": self.breath_signal,
                          "walking": self.walk_on, "night": self.maternal is not None and not self._in_day(),
                          "wall_scale": self.env.cramp, "receptor_output": self.receptor_output.copy(),
                          "hand_head": hh, "hand_head_gap": gap})
        truth = Truth(self.receptor_region.copy(), source[self.perm].astype(np.int64),
                      intervention=self.interventions[-1]["kind"] if self.interventions else None,
                      extra=extra)
        return obs, truth

    # public API ---------------------------------------------------------------------------
    def reset(self) -> tuple[Observation, Truth]:
        self.t = 0
        self.body.q = self.body.rest.copy()
        self.body.v = np.zeros(N_JOINTS)
        self.drift = np.zeros(6)
        self.drift_ou = np.zeros(6)
        self.env.set_frame(self.drift[:2], self.drift[2])
        self.env.set_progress(0.0)
        h = self.dt / self.substeps
        for _ in range(self.settle_steps):
            for _ in range(self.substeps):
                self._substep(np.zeros(N_JOINTS), h)
        self._proprio_hist.clear()
        p0 = self._true_proprio()
        for _ in range(self._proprio_hist.maxlen):
            self._proprio_hist.append(p0)
        self._sense_hist.clear()
        self.interventions = []
        self.env.patch = None
        self.dev_age, self.hour, self.time_s = 0.0, 0.0, 0.0
        self.breath_on, self.breath_left, self.breath_signal = False, 0, 0.0
        self.walk_on, self.walk_left, self.rock = False, 0, np.zeros(2)
        self.adapt_state = np.zeros(N_TOUCH)
        self.slow_state = np.zeros(N_TOUCH)
        if self.delays is not None:
            self._touch_ring[:] = 0.0
            self._ring_pos = 0
            self._ring_pushes = 0
        return self._emit(advance=True)

    def delay_prefill_steps(self) -> int:
        """touch_timing_shuffle: steps still needed before every channel's delay line holds real
        receptor output, for a read with or without a new step (change log 43); 0 when full or off."""
        if self.delays is None:
            return 0
        return max(0, int(self.delays.max()) + 1 - self._ring_pushes)

    @property
    def delay_line_full(self) -> bool:
        return self.delay_prefill_steps() == 0

    def step(self, cmd: MotorCommand) -> tuple[Observation, Truth]:
        torque = np.asarray(cmd.torque, float)
        self._last_torque = torque.copy()
        h = self.dt / self.substeps
        tau_cmd = torque * self.body.tau_max
        self.ext_torque = np.zeros(N_JOINTS)
        for iv in self.interventions:
            if iv["kind"] == "passive_displacement":
                self.ext_torque[int(iv["joint"])] += float(iv["torque"]) * self.body.tau_max[int(iv["joint"])]
        if self.ladder:
            self._update_space()
            self._advance_rhythms()
        else:
            self.env.set_progress(self._progress())
        self._advance_drift()
        for _ in range(self.substeps):
            self._substep(tau_cmd, h)
        self.t += 1
        if self.ladder:                                     # developmental and maternal time, in real time
            self.dev_age += self.age_rate
            self.hour = (self.hour + self.hour_rate) % 24.0
            self.time_s += self.dt_s
        self._proprio_hist.append(self._true_proprio())
        out = self._emit(advance=True)
        self._tick_interventions()
        return out

    def _tick_interventions(self) -> None:
        for iv in self.interventions:
            iv["remaining"] -= 1
        self.interventions = [iv for iv in self.interventions if iv["remaining"] > 0]
        if not any(iv["kind"] == "omitted_contact" for iv in self.interventions):
            self.env.patch = None
        if not any(iv["kind"] == "passive_displacement" for iv in self.interventions):
            self.ext_torque = np.zeros(N_JOINTS)

    def sense(self) -> tuple[Observation, Truth]:
        """Observation and truth of the current state, without advancing time."""
        return self._emit()

    def receptor_positions(self) -> np.ndarray:
        """(48, 2) receptor positions at the current posture, in observation channel order."""
        E, T = self.body.kinematics()
        A, B = self.body.segments(E, T)
        return self.skin.positions(A, B)[self.perm]

    def receptor_positions_at(self, q: np.ndarray) -> np.ndarray:
        """(48, 2) receptor positions at posture ``q`` (e.g. a fixed reference posture), channel order."""
        E, T = self.body.kinematics(np.asarray(q, float))
        A, B = self.body.segments(E, T)
        return self.skin.positions(A, B)[self.perm]

    def current_proprio(self) -> np.ndarray:
        """Noise-free proprioception the agent would receive now."""
        return self._proprio_hist[0].copy()

    def apply_intervention(self, spec: Mapping[str, Any]) -> None:
        """Evaluator only. The label goes to Truth; the learner only feels the result."""
        kind = spec["kind"]
        if kind not in INTERVENTION_KINDS:
            raise ValueError(f"unknown intervention {kind!r}")
        entry = {k: v for k, v in spec.items()}
        entry["remaining"] = int(spec["duration"])
        if kind in TOUCH_KINDS:
            entry["receptor"] = int(self.perm[int(spec["channel"])])
        if kind == "omitted_contact":
            self.env.patch = (float(spec["angle"]), float(spec["half_width"]))
        self.interventions.append(entry)

    def reference_posture(self) -> np.ndarray:
        """The fixed reference posture of the skin-wave generator (limbs extended)."""
        P = self.cfg.p("protomap.reference_posture")
        q = np.array([P[j] for pair in [("shoulder", "elbow")] * 2 + [("hip", "knee")] * 2 for j in pair], float)
        return np.clip(q, self.body.lo, self.body.hi)

    def wiring(self) -> ReflexWiring:
        positions = self.receptor_positions_at(self.reference_posture()) if "protomap" in self.cfg.params else None
        return ReflexWiring(cheek=self.skin.cheek[self.perm].copy(), skin_positions=positions)

    # snapshots (for probes and intervention sessions) ---------------------------------
    def state_dict(self) -> dict[str, Any]:
        return {"t": self.t, "q": self.body.q.copy(), "v": self.body.v.copy(),
                "ext_torque": self.ext_torque.copy(), "last_torque": self._last_torque.copy(),
                "proprio_hist": [p.copy() for p in self._proprio_hist],
                "sense_hist": [[t.copy(), p.copy()] for t, p in self._sense_hist],
                "interventions": [dict(iv) for iv in self.interventions],
                "patch": None if self.env.patch is None else list(self.env.patch),
                "drift": self.drift.copy(), "drift_ou": self.drift_ou.copy(), "rng_drift": rng_state(self._rng_drift),
                "rng_noise": rng_state(self._rng_noise), "rng_events": rng_state(self._rng_events),
                "rev2": {"dev_age": self.dev_age, "hour": self.hour, "time_s": self.time_s,
                         "breath": [int(self.breath_on), self.breath_left, self.breath_signal],
                         "walk": [int(self.walk_on), self.walk_left], "rock": self.rock.copy(),
                         "adapt_state": self.adapt_state.copy(), "slow_state": self.slow_state.copy(),
                         "receptor_output": self.receptor_output.copy(),
                         "ring": self._touch_ring.copy() if self.delays is not None else np.zeros(0),
                         "ring_pos": self._ring_pos if self.delays is not None else 0,
                         "ring_pushes": self._ring_pushes if self.delays is not None else 0,
                         "rng_breathing": rng_state(self._rng_breathing), "rng_walk": rng_state(self._rng_walk),
                         **({"head": [self.head_ou.copy(), self.head_drift.copy()],
                             "rng_head": rng_state(self._rng_head)} if self.head_wall else {})}}

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.t = int(s["t"])
        self.body.q = np.array(s["q"], float)
        self.body.v = np.array(s["v"], float)
        self.ext_torque = np.array(s["ext_torque"], float)
        self._last_torque = np.array(s["last_torque"], float)
        self._proprio_hist.clear()
        self._proprio_hist.extend(np.array(p, float) for p in s["proprio_hist"])
        self._sense_hist.clear()
        self._sense_hist.extend((np.array(t, float), np.array(p, float)) for t, p in s["sense_hist"])
        self.interventions = [{k: (v.item() if isinstance(v, np.ndarray) and v.shape == () else v)
                               for k, v in dict(iv).items()} for iv in s["interventions"]]
        for iv in self.interventions:
            if isinstance(iv["kind"], np.str_):
                iv["kind"] = str(iv["kind"])
        patch = s["patch"]
        self.env.patch = None if patch is None else (float(patch[0]), float(patch[1]))
        self.drift = np.array(s["drift"], float)
        self.drift_ou = np.array(s["drift_ou"], float)
        r2 = s.get("rev2")
        if r2 is not None:
            self.dev_age, self.hour, self.time_s = float(r2["dev_age"]), float(r2["hour"]), float(r2["time_s"])
            b, w = r2["breath"], r2["walk"]
            self.breath_on, self.breath_left, self.breath_signal = bool(int(b[0])), int(b[1]), float(b[2])
            self.walk_on, self.walk_left = bool(int(w[0])), int(w[1])
            self.rock = np.array(r2["rock"], float)
            self.adapt_state = np.array(r2["adapt_state"], float)
            self.slow_state = np.array(r2.get("slow_state", np.zeros(N_TOUCH)), float)
            self.receptor_output = np.array(r2["receptor_output"], float)
            if self.delays is not None:
                self._touch_ring = np.array(r2["ring"], float)
                self._ring_pos = int(r2["ring_pos"])
                self._ring_pushes = int(r2.get("ring_pushes", 0))
            set_rng_state(self._rng_breathing, r2["rng_breathing"])
            set_rng_state(self._rng_walk, r2["rng_walk"])
            if self.head_wall:
                self.head_ou, self.head_drift = (np.array(v, float) for v in r2["head"])
                set_rng_state(self._rng_head, r2["rng_head"])
        if self.maternal is not None:
            self.env.set_frame(self._frame_offset(), self.drift[2])
        else:
            self.env.set_frame(self.drift[:2], self.drift[2])
        if self.ladder:
            self._update_space()
        else:
            self.env.set_progress(self._progress())
        set_rng_state(self._rng_drift, s["rng_drift"])
        set_rng_state(self._rng_noise, s["rng_noise"])
        set_rng_state(self._rng_events, s["rng_events"])
