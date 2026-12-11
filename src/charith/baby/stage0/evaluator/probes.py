"""Frozen-weight test batteries. Probes read the agent through pure functions and never step
the main world; the caller wraps them in ``agent.frozen()`` as a second guarantee."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..types import MotorCommand
from .metrics import selectivity, single_part_fraction


def _region_touches(labels: np.ndarray, pos: np.ndarray, rng: np.random.Generator, reps: int,
                    k, pressure, background: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Spatially coherent touches: a random receptor of each region plus its nearest members.

    ``k`` and ``pressure`` are one value or one per region; a touch presses its patch by
    ``pressure`` above ``background`` (the receptors' usual pressure; zero when None)."""
    n = len(labels)
    k = np.broadcast_to(np.asarray(k, float), (6,))
    pressure = np.broadcast_to(np.asarray(pressure, float), (6,))
    base = np.zeros(n) if background is None else np.clip(np.asarray(background, float), 0.0, 1.0)
    touches, lab = [], []
    for r in range(6):
        members = np.flatnonzero(labels == r)
        kk = int(min(max(int(round(k[r])), 1), members.size))
        for _ in range(reps):
            c = members[rng.integers(members.size)]
            order = np.argsort(np.linalg.norm(pos[members] - pos[c], axis=1), kind="stable")
            t = base.copy()
            idx = members[order[:kk]]
            t[idx] = np.clip(base[idx] + pressure[r], 0.0, 1.0)
            touches.append(t)
            lab.append(r)
    return np.array(touches), np.array(lab)


def probe_stimulus(P: Mapping[str, Any], match: Mapping[str, Any] | None) -> tuple[np.ndarray, np.ndarray]:
    """Per-region patch size and pressure: the run's own medians where it touched a region,
    else the declared defaults (``receptors``, ``pressure``)."""
    from ..types import REGIONS
    k = np.full(6, float(P["receptors"]))
    p = np.full(6, float(P["pressure"]))
    if match:
        for i, r in enumerate(REGIONS):
            kk, pp = match["patch"].get(r), match["pressure"].get(r)
            if kk is not None and np.isfinite(kk) and kk >= 1:
                k[i] = kk
            if pp is not None and np.isfinite(pp) and pp > 0:
                p[i] = pp
    return k, p


def runwide_stimulus(match: Mapping[str, Any]) -> dict[str, Any]:
    """Revision 2 (change log 38): every region is pressed with one run-wide pressure and patch
    size, the run's pooled medians of receptor output while touched, so stimulus strength cannot
    differ by region (the confound of the per-region match, entry 32)."""
    from ..types import REGIONS
    p, k = match.get("pressure_all"), match.get("patch_all")
    return {"pressure": {r: p for r in REGIONS}, "patch": {r: k for r in REGIONS},
            "pressure_all": p, "patch_all": k}


def body_map_probe(agent, world, rng: np.random.Generator, P: Mapping[str, Any],
                   match: Mapping[str, Any] | None = None, touch_only: bool = False) -> dict[str, Any]:
    """Touch each body region in turn (motor silent, learning frozen); selectivity vs. a
    shuffled-label null that keeps the receptor count of every region.

    Probe touches match the run (review section 2): each region's patch size and pressure are
    the run's own medians (``match``, from ``ContactStats.probe_match``), pressed on top of the
    receptors' running-mean pressure, so a constantly pressed back is not "released" by every
    stimulus. For the joint map posture is held at its running mean, and ``touch_only`` scores the
    touch weights alone, so posture cannot decide the result.

    Responses a_j = exp(-||x - w_j||^2 / sigma2) with a scale-free width, sigma2 = sigma_scale x
    the median squared distance of the real-label stimuli (used for the null too). Validated on
    ground-truth maps (tests/baby/stage0/test_body_map.py): it passes a region-tuned map and
    rejects random and cross-region maps; a fixed width saturates and does neither."""
    region = world.receptor_region
    pos = world.receptor_positions()
    reps = int(P["repetitions"])
    k, pressure = probe_stimulus(P, match)
    background = agent.touch_norm.mean                 # the touch map's normaliser
    thr = float(P["si_threshold"])
    touches, lab = _region_touches(region, pos, rng, reps, k, pressure, background)
    D = agent.body_map_distances(touches, None, touch_only=touch_only)
    sigma2 = float(P["sigma_scale"]) * float(np.median(D))
    si, pref = selectivity(np.exp(-D / sigma2), lab)
    frac = single_part_fraction(si, thr)
    null = []
    for _ in range(int(P["shuffles"])):
        shuffled = rng.permutation(region)
        ts, ls = _region_touches(shuffled, pos, rng, reps, k, pressure, background)
        si_s, _ = selectivity(np.exp(-agent.body_map_distances(ts, None, touch_only=touch_only) / sigma2), ls)
        null.append(single_part_fraction(si_s, thr))
    null = np.array(null)
    return {
        "single_part_fraction": frac, "mean_si": float(si.mean()),
        "null_mean": float(null.mean()), "null_p95": float(np.quantile(null, 0.95)),
        "p_value": float((1 + np.sum(null >= frac)) / (1 + null.size)),
        "beats_null": bool(frac > np.quantile(null, 0.95)),
        "selective_units_by_region": np.bincount(pref[si > thr], minlength=6).tolist(),
        "sigma2": sigma2, "patch": k.tolist(), "pressure": pressure.tolist(),
    }


def maturation_probe(agent, world, rng: np.random.Generator, P: Mapping[str, Any]) -> dict[str, Any]:
    """Settled response of the body sheet to region touches (needs lateral dynamics).

    burst probability: share of stimuli activating more than half the units (peak > threshold);
    specificity: share of the time-averaged activity in units preferring the stimulated region;
    latency: settling steps to peak total activity; persistence: last / peak total activity."""
    region, pos = world.receptor_region, world.receptor_positions()
    touches, lab = _region_touches(region, pos, rng, int(P["repetitions"]), int(P["receptors"]), float(P["pressure"]),
                                   agent.touch_norm.mean)
    trace = agent.body_map_settling(touches, None)
    if trace is None:
        return {}
    reg = agent.body_sheet.lateral.regime(trace)
    act = reg["mean_activity"]                                     # (stimuli, units)
    pref = np.stack([act[lab == r].mean(axis=0) for r in range(6)]).argmax(axis=0)
    total = np.maximum(act.sum(axis=1), 1e-12)
    spec = np.array([act[i, pref == lab[i]].sum() for i in range(len(lab))]) / total
    return {"burst_probability": float(np.mean(reg["active_fraction"] > 0.5)),
            "active_fraction": float(np.mean(reg["active_fraction"])),
            "specificity": float(np.mean(spec)), "latency": float(np.mean(reg["latency"])),
            "persistence": float(np.mean(reg["persistence"]))}


def visual_probe(agent, P: Mapping[str, Any]) -> dict[str, Any]:
    """Receptive-field localisation and orientation diversity of the visual map (frozen weights)."""
    from ..learner.visual_map import rf_metrics
    if agent.visual_map is None:
        return {}
    return rf_metrics(agent.visual_map.w, agent.visual_map.patch, float(P["min_anisotropy"]))


def eye_opening_probe(agent, rng: np.random.Generator, P: Mapping[str, Any], scene_params: Mapping[str, Any]) -> dict[str, Any]:
    """Learning speed at eye opening: a copy of the visual map trains on new moving scenes (same
    rule and rate it would use) and is scored by reconstruction of held-out scene patches.
    Speed = updates until 90% of the asymptotic (final) reconstruction gain over the start."""
    from ..world.scenes import MovingScenes
    if agent.visual_map is None:
        return {}
    vm = agent.visual_map
    w_saved = vm.w.copy()
    upd, wins = vm.updates, vm.wins.copy()
    test_scenes = MovingScenes(scene_params, np.random.default_rng(int(rng.integers(2**31))))
    test = np.array([vm.sample_patch(test_scenes.step(), rng) for _ in range(int(P["test_patches"]))])
    train_scenes = MovingScenes(scene_params, np.random.default_rng(int(rng.integers(2**31))))
    rate = vm.eta * float(P["plasticity"])
    curve = [vm.reconstruction(test)]
    every = int(P["eval_every"])
    plastic = vm.plastic
    vm.plastic = True
    try:
        for u in range(1, int(P["updates"]) + 1):
            vm.learn_patch(vm.sample_patch(train_scenes.step(), rng), rate)
            if u % every == 0:
                curve.append(vm.reconstruction(test))
    finally:
        vm.w, vm.updates, vm.wins, vm.plastic = w_saved, upd, wins, plastic
    curve = np.array(curve)
    absolute = np.flatnonzero(curve >= 0.9 * curve[-1])
    gain = curve[-1] - curve[0]
    of_gain = np.flatnonzero(curve >= curve[0] + 0.9 * gain) if gain > 0 else np.array([0])
    return {"start": float(curve[0]), "final": float(curve[-1]),
            "updates_to_90pct": int(absolute[0] * every),          # guide: 90% of the asymptote
            "updates_to_90pct_of_gain": int(of_gain[0] * every),
            "curve": curve.tolist()}


def twitch_probe(agent, world, P: Mapping[str, Any]) -> dict[str, Any]:
    """Responses to isolated twitches at a fixed count per probe (twitch rate held constant).

    Each joint gets one twitch (amplitude x muscle(age), ``twitch_steps`` long) from rest, with the
    motor generator otherwise silent. The body sheet's activity over the following ``window`` steps,
    minus the pre-twitch activity, is split into a burst component (share of units whose activity
    rises by more than ``rise``) and a specific component (mean rise of the ``top_k`` units)."""
    if agent.body_sheet is None:
        return {}
    snapshot = world.state_dict()
    bursts, specific = [], []
    amp = float(P["amplitude"]) * agent.motor.muscle(agent.age)
    try:
        for j in range(8):
            world.load_state_dict(snapshot)
            obs, _ = world.sense()
            agent.observe(obs)
            base = agent.bm_activity.copy()
            rises = []
            for s in range(int(P["twitch_steps"]) + int(P["window"])):
                torque = np.zeros(8, np.float32)
                if s < int(P["twitch_steps"]):
                    torque[j] = np.float32(np.sign(P["direction"]) * amp)
                cmd = MotorCommand(torque)
                agent.cache_predictions(cmd)
                obs, _ = world.step(cmd)
                agent.observe(obs)
                if s >= int(P["twitch_steps"]) - 1:
                    rises.append(agent.bm_activity - base)
            rise = np.max(np.array(rises), axis=0)
            bursts.append(float(np.mean(rise > float(P["rise"]))))
            specific.append(float(np.sort(rise)[-int(P["top_k"]):].mean()))
    finally:
        world.load_state_dict(snapshot)
    return {"burst_component": float(np.mean(bursts)), "specific_component": float(np.mean(specific)),
            "n_twitches": 8}
