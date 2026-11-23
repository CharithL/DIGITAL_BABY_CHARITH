"""Why does tightening the womb barely change touch? World-only diagnostics on calibration seeds.

For each ellipse scale (axes x scale) the world runs under the agent's motor generator, with the
learners switched off (they never influence movement). Per step it records the pressures twice:
as the receptors report them (threshold applied) and before the threshold. It also runs a
motor-silent body (zero torque) to see where the limbs rest. Prints one JSON line per setting.

    python scripts/stage0_contact_diagnostics.py --seeds 101,102,103 --steps 20000
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import _bootstrap  # noqa: F401
from charith.baby.stage0.config import load_config
from charith.baby.stage0.learner.agent import Stage0Agent
from charith.baby.stage0.seeds import SeedTree
from charith.baby.stage0.types import N_JOINTS, REGIONS, MotorCommand
from charith.baby.stage0.world.world import World


def _raw_and_seen(world: World) -> tuple[np.ndarray, np.ndarray]:
    thr = world.touch_threshold
    world.touch_threshold = 0.0
    raw = world._pressures()                 # (3, 48) body order, before the threshold
    world.touch_threshold = thr
    seen = np.where(raw >= thr, raw, 0.0)
    return raw, seen


def one(scale: float, seed: int, steps: int, silent: bool) -> dict:
    axes = [6.0 * scale, 8.8 * scale]
    cfg = load_config(overrides={"total_steps": steps, "body_map": False, "forward_model": False,
                                 "attribution": False,
                                 "params": {"wall": {"ellipse": {"axes": axes}}, "interventions": {"session_steps": 0}}})
    seeds = SeedTree(seed)
    world = World(cfg, seeds.subtree("world"))
    world.reset()
    agent = Stage0Agent(cfg, seeds.subtree("agent"), wiring=world.wiring())
    region = world.skin.region
    n = {"any_seen": 0, "any_raw": 0, "wall_seen": 0, "wall_raw": 0}
    reg_seen = np.zeros(6)
    reg_raw = np.zeros(6)
    wall_raw_values = []
    for t in range(steps):
        state, age = agent.clock.tick(t)
        cmd = MotorCommand(np.zeros(N_JOINTS, np.float32)) if silent else agent.act(state, age)
        world.step(cmd)
        raw, seen = _raw_and_seen(world)
        tr, ts = raw.max(axis=0), seen.max(axis=0)
        n["any_raw"] += tr.max() > 0
        n["any_seen"] += ts.max() > 0
        n["wall_raw"] += raw[0].max() > 0
        n["wall_seen"] += seen[0].max() > 0
        for r in range(6):
            reg_raw[r] += tr[region == r].max() > 0
            reg_seen[r] += ts[region == r].max() > 0
        if raw[0].max() > 0:
            wall_raw_values.append(float(raw[0].max()))
    w = np.array(wall_raw_values) if wall_raw_values else np.zeros(1)
    return {"scale": scale, "seed": seed, "silent": silent, "steps": steps,
            "duty_seen": n["any_seen"] / steps, "duty_raw": n["any_raw"] / steps,
            "wall_duty_seen": n["wall_seen"] / steps, "wall_duty_raw": n["wall_raw"] / steps,
            "region_duty_seen": {REGIONS[r]: reg_seen[r] / steps for r in range(6)},
            "region_duty_raw": {REGIONS[r]: reg_raw[r] / steps for r in range(6)},
            "wall_peak_pressure_when_touching": {"median": float(np.median(w)), "p90": float(np.quantile(w, 0.9)),
                                                 "share_below_threshold": float(np.mean(w < world.touch_threshold))}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="101,102,103")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--scales", default="1.0,0.9,0.8")
    ap.add_argument("--jobs", type=int, default=18)
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    scales = [float(s) for s in a.scales.split(",")]
    jobs = [(sc, s, a.steps, silent) for sc in scales for s in seeds for silent in (False, True)]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for row in pool.map(one, *zip(*jobs)):
            print(json.dumps(row, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
