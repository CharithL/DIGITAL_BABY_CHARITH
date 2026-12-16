"""Intervention harness. Each intervention logs its truth label; the learner only feels the result.

| kind                            | what happens                                                  |
|---------------------------------|---------------------------------------------------------------|
| passive_displacement            | external torque moves a joint; motor generator held silent    |
| delayed_feedback                | an extra k-step sensory delay for a window                    |
| omitted_contact                 | a patch of the wall is removed for a moment                   |
| external_touch                  | a probe presses chosen receptors                              |
| external_touch_during_movement  | an external touch delivered at the onset of an own movement   |

``run_session`` runs a sealed test session: the world is snapshotted and restored, the agent is
frozen (no learning, state restored afterwards), so interventions never become training data.

External touches (external, mixed and cheek touches) are matched to the run's own self-touch
(review section 4): pressure, patch size (receptors) and duration are the medians of the run's
self-contact (``ContactStats.self_touch_match``), so external touch differs from self-touch in
its cause, not in how it feels. Without a match the declared defaults are used.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..types import STATES

KINDS = ("passive_displacement", "delayed_feedback", "omitted_contact", "external_touch",
         "external_touch_during_movement")


def _valid(match: Mapping[str, Any] | None) -> bool:
    return bool(match) and all(np.isfinite(match.get(k, np.nan)) and match.get(k, 0) > 0
                               for k in ("pressure", "patch", "duration"))


def touch_spec(kind: str, channel: int, rng: np.random.Generator, P: Mapping[str, Any],
               match: Mapping[str, Any] | None) -> dict[str, Any]:
    if _valid(match):
        return {"kind": kind, "channel": int(channel), "pressure": float(match["pressure"]),
                "patch": int(max(round(match["patch"]), 1)), "duration": int(max(round(match["duration"]), 1))}
    return {"kind": kind, "channel": int(channel), "pressure": float(P["touch_pressure"]),
            "radius": float(P["touch_radius"]),
            "duration": int(rng.integers(P["touch_steps"][0], P["touch_steps"][1] + 1))}


def make_spec(kind: str, rng: np.random.Generator, world, P: Mapping[str, Any],
              match: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if kind == "passive_displacement":
        joint = int(rng.integers(8))
        return {"kind": kind, "joint": joint, "torque": float(rng.choice((-1.0, 1.0)) * P["passive_torque"]),
                "duration": int(rng.integers(P["passive_steps"][0], P["passive_steps"][1] + 1))}
    if kind == "delayed_feedback":
        return {"kind": kind, "delay": int(P["delay_steps"]), "duration": int(P["delay_window"])}
    if kind == "omitted_contact":
        return {"kind": kind, "angle": float(rng.uniform(-np.pi, np.pi)), "half_width": float(P["patch_half_width"]),
                "duration": int(P["patch_steps"])}
    return touch_spec(kind, int(rng.integers(len(world.receptor_region))), rng, P, match)


def cheek_touch_spec(world, rng: np.random.Generator, P: Mapping[str, Any],
                     match: Mapping[str, Any] | None = None) -> dict[str, Any]:
    cheeks = np.flatnonzero(world.wiring().cheek)
    spec = touch_spec("external_touch", int(rng.choice(cheeks)), rng, P, match)
    if not _valid(match):
        spec["duration"] = int(P["touch_steps"][1])
    return spec


def run_session(agent, world, rng: np.random.Generator, P: Mapping[str, Any],
                match: Mapping[str, Any] | None = None) -> dict[str, np.ndarray]:
    """Drive the agent and world with scheduled interventions; return per-step records.

    The session alternates active-sleep and wake-like blocks (``block_steps``) and starts an
    intervention every ``gap`` steps (uniform in ``gap_steps``). Cheek touches are added in the
    wake-like blocks so the orienting readout can be compared for self and external touch.
    """
    steps = int(P["session_steps"])
    block = int(P["block_steps"])
    snapshot = world.state_dict()
    rec: dict[str, list] = {k: [] for k in ("E", "R", "p_self", "orient", "state", "label", "moving",
                                            "onset_self", "onset_ext", "cheek_self", "cheek_ext",
                                            "proprio_change", "n_self_touch", "p_self_touch",
                                            "n_ext_touch", "p_ext_touch")}
    pending_mixed = False
    next_at = int(rng.integers(*P["gap_steps"]))
    cheek = world.wiring().cheek
    prev_touch = np.zeros(len(cheek), bool)
    prev_proprio = world.current_proprio()
    try:
        with agent.frozen():
            for t in range(steps):
                state = STATES[0] if (t // block) % 2 == 0 else STATES[2]
                if t == next_at:
                    kind = KINDS[int(rng.integers(len(KINDS)))]
                    if state == STATES[2] and rng.random() < float(P["cheek_share"]):
                        kind = "cheek_touch"
                    if kind == "external_touch_during_movement":
                        pending_mixed = True
                    else:
                        spec = (cheek_touch_spec(world, rng, P, match) if kind == "cheek_touch"
                                else make_spec(kind, rng, world, P, match))
                        if spec["kind"] == "passive_displacement":
                            agent.motor.hold_silent(spec["duration"] + int(P["silent_margin"]))
                        world.apply_intervention(spec)
                    next_at = t + int(rng.integers(*P["gap_steps"]))
                cmd = agent.act(state, agent.age)
                moving = bool(np.any(cmd.torque != 0))
                if pending_mixed and moving:
                    spec = make_spec("external_touch_during_movement", rng, world, P, match)
                    world.apply_intervention(spec)
                    pending_mixed = False
                agent.cache_predictions(cmd)
                obs, truth = world.step(cmd)
                agent.observe(obs)
                out = agent.outputs()
                active = truth.contact_source > 0
                new = active & ~prev_touch
                prev_touch = active
                src = truth.contact_source
                rec["E"].append(out.motor_evidence)
                rec["R"].append(out.residual)
                rec["p_self"].append(out.p_self)
                rec["orient"].append(out.orient)
                rec["state"].append(state)
                rec["label"].append(truth.intervention or "")
                rec["moving"].append(moving)
                rec["onset_self"].append(bool(np.any(new & ((src == 1) | (src == 2)))))
                rec["onset_ext"].append(bool(np.any(new & (src == 3))))
                rec["cheek_self"].append(bool(np.any(active & cheek & ((src == 1) | (src == 2)))))
                rec["cheek_ext"].append(bool(np.any(active & cheek & (src == 3))))
                p_now = world.current_proprio()
                rec["proprio_change"].append(float(np.abs(p_now[:8] - prev_proprio[:8]).sum()))
                prev_proprio = p_now
                pressure = np.asarray((truth.extra or {}).get("pressure", np.zeros(len(src))), float)
                for name, m in (("self_touch", src == 2), ("ext_touch", src == 3)):
                    rec[f"n_{name}"].append(int(m.sum()))
                    rec[f"p_{name}"].append(float(pressure[m].mean()) if m.any() else 0.0)
    finally:
        world.load_state_dict(snapshot)
    return {k: np.array(v) for k, v in rec.items()}
