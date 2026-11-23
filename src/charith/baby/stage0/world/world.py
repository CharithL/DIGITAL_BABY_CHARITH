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
from .contacts import SEG_LIMB, SEG_PART, Skin, segment_segment
from .womb import make_environment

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
        self.total_steps = int(cfg.total_steps)
        self.continuous = cfg.contact_model == "continuous"
        self.spread = None
        self.back_mode = None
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
    def _pressures(self) -> np.ndarray:
        """(3, 48) pressure by source (wall, self, external), body order."""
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
        return np.where(out >= self.touch_threshold, out, 0.0)

    def _progress(self) -> float:
        return min(self.t / max(self.total_steps, 1), 1.0)

    def _back_pressure(self) -> np.ndarray:
        """Out-of-plane contact on the torso receptors: the drifting womb wall, or the mattress."""
        if self.back_mode == "mattress":
            return np.clip(np.full(len(self.torso_rel), self.bed_back_depth) / self.env.full_depth, 0.0, 1.0)
        lo, hi = self.back_depth
        dz, roll, pitch = self.drift[3:]
        d = lo + (hi - lo) * self._progress() + dz + roll * self.torso_rel[:, 0] + pitch * self.torso_rel[:, 1]
        return self.env.pressure(d)

    def _advance_drift(self) -> None:
        if not self.continuous:
            return
        phi = self.drift_phi
        self.drift_ou = phi * self.drift_ou + self.drift_sd * np.sqrt(1.0 - phi * phi) * self._rng_drift.normal(size=6)
        self.drift = self.drift + self.drift_smooth * (self.drift_ou - self.drift)
        self.env.set_frame(self.drift[:2], self.drift[2])

    def _emit(self, advance: bool = False) -> tuple[Observation, Truth]:
        pressure = self._pressures()
        self._last_pressure = pressure
        total = _clip(pressure.max(axis=0), 0.0, 1.0)
        source = np.where(total > 0, pressure.argmax(axis=0) + 1, 0)
        touch, proprio = total[self.perm], self._emit_proprio()
        if advance:
            self._sense_hist.append((touch, proprio))
            k = max((int(iv["delay"]) for iv in self.interventions if iv["kind"] == "delayed_feedback"), default=0)
            if k > 0:
                touch, proprio = self._sense_hist[max(0, len(self._sense_hist) - 1 - k)]
        obs = Observation(self.t, touch, proprio, np.zeros(AUDIO_FRAME), np.zeros(VISUAL_SHAPE))
        truth = Truth(self.receptor_region.copy(), source[self.perm].astype(np.int64),
                      intervention=self.interventions[-1]["kind"] if self.interventions else None,
                      extra={"q": self.body.q.copy(), "v": self.body.v.copy(),
                             "torque": self._last_torque.copy(),
                             "pressure": total[self.perm].copy()})   # true current pressure, channel order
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
        return self._emit(advance=True)

    def step(self, cmd: MotorCommand) -> tuple[Observation, Truth]:
        torque = np.asarray(cmd.torque, float)
        self._last_torque = torque.copy()
        h = self.dt / self.substeps
        tau_cmd = torque * self.body.tau_max
        self.ext_torque = np.zeros(N_JOINTS)
        for iv in self.interventions:
            if iv["kind"] == "passive_displacement":
                self.ext_torque[int(iv["joint"])] += float(iv["torque"]) * self.body.tau_max[int(iv["joint"])]
        self.env.set_progress(self._progress())
        self._advance_drift()
        for _ in range(self.substeps):
            self._substep(tau_cmd, h)
        self.t += 1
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
                "rng_noise": rng_state(self._rng_noise), "rng_events": rng_state(self._rng_events)}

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
        self.env.set_frame(self.drift[:2], self.drift[2])
        self.env.set_progress(self._progress())
        set_rng_state(self._rng_drift, s["rng_drift"])
        set_rng_state(self._rng_noise, s["rng_noise"])
        set_rng_state(self._rng_events, s["rng_events"])
