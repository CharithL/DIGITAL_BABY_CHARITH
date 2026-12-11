"""The Stage 0 step loop (guide section 0.5).

All learners are created once, at the start, and never re-created.

``exposure: legacy`` is the revision-1 loop: one run, age = t / total_steps. On the exposure ladder
(change log 37) the run is a sequence of segments: at each segment start the world, the agent and
the evaluator jump to the segment's age and maternal hour (the body and every learner continue),
and after the last segment of each gestational week the probe battery runs on frozen weights.
"""
from __future__ import annotations

import copyreg
import os
import pickle
import time
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from .config import Stage0Config
from .evaluator.evaluator import Evaluator
from .exposure import ExposurePlan
from .learner.agent import Stage0Agent
from .log import RunLog
from .provenance import numerical_stack
from .seeds import SeedTree
from .world.world import World

CHECKPOINT = "checkpoint.pkl"     # the run's whole state after the last completed gestational week


def _step(t: int, cfg: Stage0Config, world: World, agent: Stage0Agent, evaluator: Evaluator) -> None:
    state, age = agent.clock.tick(t)
    evaluator.before_step(t, agent, world)
    cmd = agent.act(state, age)              # the efference copy stays inside the agent
    agent.cache_predictions(cmd)             # predictions are made BEFORE the outcome exists
    obs, truth = world.step(cmd)             # truth goes to the evaluator only
    agent.observe(obs)                       # maps, predictors, familiarity, attribution
    if cfg.replay and state == "quiet_rest":
        agent.replay_own_sequences()
    evaluator.log(t, agent.outputs(), truth)  # logs only; never trains


def run_stage0(cfg: Stage0Config, seed: int, out_dir: str | os.PathLike,
               condition: str = "custom", meta: Mapping[str, Any] | None = None,
               checkpoint: bool = True, resume: bool = False) -> dict[str, Any]:
    """Run one simulation. On the exposure ladder, ``checkpoint`` saves the whole run state (world,
    agent, evaluator, log and their random streams) to ``<out_dir>/checkpoint.pkl`` after each
    gestational week's probes, replacing the previous one; it changes no output. ``resume`` continues
    from that file when it exists (and starts afresh when it does not): the outputs are then
    identical to an uninterrupted run's, except the wall-clock timings."""
    ckpt = Path(out_dir) / CHECKPOINT
    if resume and cfg.exposure != "legacy" and ckpt.exists():
        with open(ckpt, "rb") as fh:
            state = pickle.load(fh)
        if state["digest"] != cfg.digest() or state["seed"] != int(seed):
            raise ValueError(f"{ckpt} belongs to another config or seed")
        return _ladder(cfg, state["plan"], state["log"], state["world"], state["agent"], state["evaluator"],
                       start=state["next_segment"], loop_s=state["loop_s"], seed=seed,
                       ckpt=ckpt if checkpoint else None)
    if ckpt.exists():                            # a fresh start never inherits an old checkpoint
        ckpt.unlink()
    seeds = SeedTree(seed)
    plan = None
    if cfg.exposure != "legacy":
        plan = ExposurePlan(cfg, float(seeds.child("exposure").uniform(0.0, 24.0)))
    log = RunLog(out_dir, cfg, meta={"seed": int(seed), "condition": condition,
                                     "config_digest": cfg.digest(), "stack": numerical_stack(),
                                     **dict(meta or {})},
                 chunk_steps=int(cfg.p("log.chunk_steps")))
    world = World(cfg, seeds.subtree("world"))
    obs, truth = world.reset()
    agent = Stage0Agent(cfg, seeds.subtree("agent"), wiring=world.wiring())
    evaluator = Evaluator(cfg, seeds.subtree("evaluator"), log)
    pre = world.delay_prefill_steps()
    if pre:                                      # touch_timing_shuffle: no channel starts empty
        obs, truth = _prefill_delays(pre, plan.segments[0], world, agent)
        log.event(0, "delay_prefill", steps=pre)
    waves = agent.wave_phase()                   # touch_protomap (schedule v1): early active sleep, before movement
    if waves:
        log.event(0, "wave_phase", steps=waves, waves=agent.skin_waves.waves)
    agent.observe(obs)
    evaluator.start(agent, world, truth)
    t_loop = time.perf_counter()
    if plan is None:
        for t in range(cfg.total_steps):
            _step(t, cfg, world, agent, evaluator)
            if evaluator.probe_due(t):
                with agent.frozen():                  # no learning during probes
                    evaluator.run_probes(t, agent, world)
    else:
        log.event(0, "exposure", rung=plan.rung, segments=len(plan), phase_hours=plan.phase_hours)
        return _ladder(cfg, plan, log, world, agent, evaluator, start=0, loop_s=0.0, seed=seed,
                       ckpt=Path(out_dir) / CHECKPOINT if checkpoint else None, t_loop=t_loop)
    loop_s = time.perf_counter() - t_loop
    return _finish(cfg, plan, log, world, agent, evaluator, loop_s, out_dir)


def _ladder(cfg, plan, log, world, agent, evaluator, start: int, loop_s: float, seed: int,
            ckpt: Path | None, t_loop: float | None = None) -> dict[str, Any]:
    """The exposure-ladder loop from segment ``start``, checkpointing after each week's probes."""
    t_loop = time.perf_counter() if t_loop is None else t_loop
    for k in range(start, len(plan)):
        seg = plan.segments[k]
        world.begin_segment(seg.age, seg.hour)
        agent.begin_segment(seg.t0, seg.age, seg.hour)
        evaluator.begin_segment(seg, world)
        for t in range(seg.t0, seg.t0 + seg.steps):
            _step(t, cfg, world, agent, evaluator)
        if seg.probe_after:
            with agent.frozen():
                evaluator.run_probes(seg.t0 + seg.steps - 1, agent, world)
            if ckpt is not None and k + 1 < len(plan):
                _save_checkpoint(ckpt, {"digest": cfg.digest(), "seed": int(seed), "next_segment": k + 1,
                                        "loop_s": loop_s + time.perf_counter() - t_loop, "plan": plan,
                                        "log": log, "world": world, "agent": agent, "evaluator": evaluator})
    loop_s += time.perf_counter() - t_loop
    out = _finish(cfg, plan, log, world, agent, evaluator, loop_s, log.dir)
    if ckpt is not None and ckpt.exists():
        ckpt.unlink()                            # a finished run needs no checkpoint
    return out


def _proxy(d: dict) -> MappingProxyType:
    return MappingProxyType(d)


_DISPATCH = {**copyreg.dispatch_table, MappingProxyType: lambda m: (_proxy, (dict(m),))}


def _save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    """Write atomically: a crash while writing leaves the previous checkpoint in place."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickler = pickle.Pickler(fh, protocol=pickle.HIGHEST_PROTOCOL)
        pickler.dispatch_table = _DISPATCH             # the frozen config's read-only mappings
        pickler.dump(state)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _finish(cfg, plan, log, world, agent, evaluator, loop_s: float, out_dir) -> dict[str, Any]:
    metrics = evaluator.finish(agent, world)
    log.metrics(metrics)
    log.close()
    per_1000 = _mean(log.wall_per_1000) if plan is None else 1000.0 * loop_s / max(cfg.total_steps, 1)
    return {"run_dir": str(Path(out_dir)), "metrics": metrics, "mean_wall_s_per_1000_steps": per_1000,
            "loop_wall_s": loop_s}


def _prefill_delays(steps: int, first, world: World, agent: Stage0Agent):
    """Before anything is observed, the world and the movement generator run unobserved (no
    learner sees these steps, no statistic counts them) until every timing-shuffle delay line holds
    real receptor output, so the first observation and every segment start have all channels filled
    (change log 43). Returns the observation the agent sees first."""
    world.begin_segment(first.age, first.hour)
    for t in range(steps):
        state, age = agent.clock.tick(t)
        world.step(agent.act(state, age))
    if hasattr(agent.clock, "episodes"):          # the prefill is not schedule experience
        agent.clock.episodes.clear()
    if not world.delay_line_full:
        raise RuntimeError("timing-shuffle delay lines are still unfilled after the prefill")
    return world.sense()


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None
