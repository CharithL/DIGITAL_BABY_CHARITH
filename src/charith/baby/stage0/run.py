"""The Stage 0 step loop (guide section 0.5).

All learners are created once, at the start, and never re-created.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from .config import Stage0Config
from .evaluator.evaluator import Evaluator
from .learner.agent import Stage0Agent
from .log import RunLog
from .seeds import SeedTree
from .world.world import World


def run_stage0(cfg: Stage0Config, seed: int, out_dir: str | os.PathLike,
               condition: str = "custom", meta: Mapping[str, Any] | None = None) -> dict[str, Any]:
    seeds = SeedTree(seed)
    log = RunLog(out_dir, cfg, meta={"seed": int(seed), "condition": condition,
                                     "config_digest": cfg.digest(), **dict(meta or {})},
                 chunk_steps=int(cfg.p("log.chunk_steps")))
    world = World(cfg, seeds.subtree("world"))
    obs, truth = world.reset()
    agent = Stage0Agent(cfg, seeds.subtree("agent"), wiring=world.wiring())
    evaluator = Evaluator(cfg, seeds.subtree("evaluator"), log)
    waves = agent.wave_phase()                   # touch_protomap: early active sleep, before movement
    if waves:
        log.event(0, "wave_phase", steps=waves, waves=agent.skin_waves.waves)
    agent.observe(obs)
    evaluator.start(agent, world, truth)
    for t in range(cfg.total_steps):
        state, age = agent.clock.tick(t)
        evaluator.before_step(t, agent, world)
        cmd = agent.act(state, age)              # the efference copy stays inside the agent
        agent.cache_predictions(cmd)             # predictions are made BEFORE the outcome exists
        obs, truth = world.step(cmd)             # truth goes to the evaluator only
        agent.observe(obs)                       # maps, predictors, familiarity, attribution
        if cfg.replay and state == "quiet_rest":
            agent.replay_own_sequences()
        evaluator.log(t, agent.outputs(), truth)  # logs only; never trains
        if evaluator.probe_due(t):
            with agent.frozen():                  # no learning during probes
                evaluator.run_probes(t, agent, world)
    metrics = evaluator.finish(agent, world)
    log.metrics(metrics)
    log.close()
    return {"run_dir": str(Path(out_dir)), "metrics": metrics,
            "mean_wall_s_per_1000_steps": _mean(log.wall_per_1000)}


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None
