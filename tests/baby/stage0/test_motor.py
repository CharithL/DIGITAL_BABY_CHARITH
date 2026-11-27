"""S2: clock and motor generator."""
import numpy as np
import pytest

from charith.baby.stage0.agent.clock import Clock
from charith.baby.stage0.agent.motor import MotorGenerator
from _legacy import load_config   # revision-1 mechanisms: revision 2 pinned off
from charith.baby.stage0.learner.agent import Stage0Agent
from charith.baby.stage0.seeds import SeedTree
from charith.baby.stage0.types import STATES
from charith.baby.stage0.world.world import World

AS, QR, WL = STATES


def motor(seed=1, **flags):
    cfg = load_config(overrides={"total_steps": 10_000, **flags})
    return cfg, MotorGenerator(cfg, SeedTree(seed).subtree("agent").subtree("motor"))


def test_twitch_statistics():
    _, gen = motor(weak_early_muscle=False)
    cmds, onset_sizes = [], []
    for _ in range(10_000):
        cmds.append(gen.step(AS, 1.0))
        if gen.last_onsets:
            onset_sizes.append(gen.last_onsets)
    cmds = np.array(cmds)
    active = np.abs(cmds) > 0
    assert active.any(axis=1).mean() < 0.25                     # sparse
    assert np.mean(np.array(onset_sizes) == 1) > 0.8              # usually a single joint
    assert max(onset_sizes) >= 2                                  # occasional coordinated bouts
    for j in range(8):                                            # impulses last 1-3 steps
        runs = np.diff(np.flatnonzero(np.diff(np.r_[0, active[:, j].astype(int), 0])))[::2]
        assert runs.size and runs.min() >= 1 and runs.max() <= 3
    assert np.abs(cmds[active]).max() <= 1.0


def test_wake_is_smooth_and_multi_joint_and_quiet_rest_is_near_silent():
    _, gen = motor(weak_early_muscle=False)
    wake = np.array([gen.step(WL, 1.0) for _ in range(5000)])
    quiet = np.array([gen.step(QR, 1.0) for _ in range(5000)])
    sleep = np.array([gen.step(AS, 1.0) for _ in range(5000)])
    moving = np.abs(wake).sum(axis=1) > 0
    assert moving.mean() > 0.3
    assert np.mean((np.abs(wake[moving]) > 0).sum(axis=1) >= 3) > 0.9
    lag1 = lambda x: np.corrcoef(x[:-1], x[1:])[0, 1]
    assert np.mean([lag1(wake[moving][:, j]) for j in range(8)]) > 0.8
    assert np.abs(quiet).sum(axis=1).mean() < 0.05 * np.abs(sleep).sum(axis=1).mean()


def _budget_by_state(twitches, seed=3, steps=10_000):
    cfg = load_config(overrides={"total_steps": steps, "twitches": twitches})
    agent = Stage0Agent(cfg, SeedTree(seed).subtree("agent"))
    budget = {s: 0.0 for s in STATES}
    for t in range(steps):
        state, age = agent.clock.tick(t)
        budget[state] += float(np.abs(agent.act(state, age).torque).sum())
    return budget


def test_matched_budget_equals_twitch_budget_per_state():
    real, matched = _budget_by_state(True), _budget_by_state(False)
    for s in (AS, WL):
        assert abs(matched[s] - real[s]) <= 0.05 * real[s], (s, real[s], matched[s])
    assert abs(matched[QR] - real[QR]) <= 0.05 * real[AS] / 10


def test_matched_budget_replaces_twitches_with_continuous_movement():
    cfg = load_config(overrides={"total_steps": 5000, "twitches": False})
    gen = MotorGenerator(cfg, SeedTree(3).subtree("agent").subtree("motor"))
    cmds = np.array([gen.step(AS, 1.0) for _ in range(3000)])[500:]
    assert (np.abs(cmds).sum(axis=1) > 0).mean() > 0.95           # continuous, not sparse
    assert np.abs(cmds).max() < 0.3                               # and low-amplitude


def test_efference_copy_equals_executed_command():
    cfg = load_config(overrides={"total_steps": 400})
    world = World(cfg, SeedTree(5).subtree("world"))
    world.reset()
    agent = Stage0Agent(cfg, SeedTree(5).subtree("agent"))
    for t in range(400):
        state, age = agent.clock.tick(t)
        cmd = agent.act(state, age)
        _, truth = world.step(cmd)
        np.testing.assert_array_equal(agent.efference.astype(float), truth.extra["torque"])
        np.testing.assert_array_equal(agent.efference, cmd.torque)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_state_shares_within_tolerance(seed):
    cfg = load_config(overrides={"total_steps": 10_000})
    clock = Clock(cfg, SeedTree(seed).child("clock"))
    states = [clock.tick(t)[0] for t in range(10_000)]
    target = cfg.p("clock.shares")
    for s in STATES:
        assert abs(states.count(s) / len(states) - target[s]) < 0.08, s


def test_clock_age_and_idempotent_tick():
    cfg = load_config(overrides={"total_steps": 1000})
    clock = Clock(cfg, SeedTree(1).child("clock"))
    assert clock.tick(0) == clock.tick(0)
    assert clock.tick(500)[1] == 0.5
    assert clock.weeks_at(0.0) == 24 and clock.weeks_at(1.0) == 40


def test_weak_early_muscle_scales_with_age():
    _, gen = motor()
    assert gen.muscle(0.0) == pytest.approx(0.3) and gen.muscle(1.0) == pytest.approx(1.0)
    _, strong = motor(weak_early_muscle=False)
    assert strong.muscle(0.0) == 1.0
