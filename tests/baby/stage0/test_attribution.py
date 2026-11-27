"""S5: attribution, orienting readout and the intervention harness."""
import math

import numpy as np
import pytest

from _legacy import load_config   # revision-1 mechanisms: revision 2 pinned off
from charith.baby.stage0.evaluator.interventions import KINDS, make_spec, run_session
from charith.baby.stage0.learner.agent import Stage0Agent
from charith.baby.stage0.learner.attribution import Attribution, OrientingReadout
from charith.baby.stage0.seeds import SeedTree
from charith.baby.stage0.types import MotorCommand
from charith.baby.stage0.world.world import World


def make(env="womb", seed=1, **flags):
    cfg = load_config(overrides={"environment": env, "total_steps": 5000, **flags})
    world = World(cfg, SeedTree(seed).subtree("world"))
    obs, truth = world.reset()
    agent = Stage0Agent(cfg, SeedTree(seed).subtree("agent"), wiring=world.wiring())
    agent.observe(obs)
    return cfg, world, agent


def test_attribution_probabilities():
    att = Attribution(load_config())
    ps, pu, pc = att(10.0, 0.0)
    assert ps > 0.9 and pu < 0.05
    ps, pu, pc = att(-10.0, 50.0)
    assert pu > 0.9 and ps < 0.05
    for E in (-3, 0, 3):
        for R in (0, 2, 8):
            p = att(E, R)
            assert all(0 <= v <= 1 for v in p) and sum(p) == pytest.approx(1.0)
    assert att(1.0, 1.0)[0] > att(0.0, 1.0)[0] and att(1.0, 1.0)[0] > att(1.0, 4.0)[0]
    assert all(math.isnan(v) for v in att(float("nan"), 1.0))


def test_orienting_only_in_wake_and_attenuated_by_p_self():
    cfg = load_config()
    cheek = np.zeros(48, bool)
    cheek[[3, 7]] = True
    readout = OrientingReadout(cfg, cheek)
    touch = np.zeros(48)
    touch[3] = 0.8
    assert readout(touch, 0.0, "active_sleep") == 0.0
    assert readout(touch, 0.0, "wake_like") > readout(touch, 1.0, "wake_like") > 0


@pytest.mark.parametrize("kind", KINDS)
def test_each_intervention_produces_its_truth_label(kind):
    cfg, world, _ = make()
    spec = make_spec(kind, np.random.default_rng(3), world, cfg.p("interventions"))
    world.apply_intervention(spec)
    labels = [world.step(MotorCommand.zero())[1].intervention for _ in range(spec["duration"] + 3)]
    assert labels[: spec["duration"]] == [kind] * spec["duration"]
    assert labels[-1] is None


def test_external_touch_is_felt_as_external():
    cfg, world, _ = make("open")
    spec = make_spec("external_touch", np.random.default_rng(0), world, cfg.p("interventions"))
    world.apply_intervention(spec)
    obs, truth = world.step(MotorCommand.zero())
    assert obs.touch[spec["channel"]] > 0 and truth.contact_source[spec["channel"]] == 3


def test_passive_displacement_moves_the_joint_without_a_command():
    cfg, world, _ = make("open")
    q0 = world.body.q.copy()
    world.apply_intervention({"kind": "passive_displacement", "joint": 2, "torque": 1.5, "duration": 4})
    for _ in range(6):
        _, truth = world.step(MotorCommand.zero())
        assert not truth.extra["torque"].any()
    assert abs(world.body.q[2] - q0[2]) > 0.02


def test_delayed_feedback_delays_the_observation():
    cfg, w1, _ = make()
    _, w2, _ = make()
    w2.apply_intervention({"kind": "delayed_feedback", "delay": 5, "duration": 30})
    cmd = MotorCommand(np.full(8, 0.6, np.float32))
    touch1, touch2 = [], []
    for _ in range(20):
        o1, _ = w1.step(cmd)
        o2, _ = w2.step(cmd)
        touch1.append(o1.proprio.copy())
        touch2.append(o2.proprio.copy())
    np.testing.assert_allclose(touch2[10][8:], touch1[5][8:], atol=0.06)   # velocities, 5 steps late


def test_omitted_contact_removes_a_wall_patch():
    cfg, world, _ = make()
    world.apply_intervention({"kind": "omitted_contact", "angle": -np.pi / 2, "half_width": 0.6, "duration": 5})
    world.step(MotorCommand.zero())
    bottom = world.env.center + np.array([0.0, -world.env.axes[1]])
    depth, _ = world.env.depth(bottom[None], np.array([0.5]))
    assert depth[0] == -np.inf
    for _ in range(6):
        world.step(MotorCommand.zero())
    depth, _ = world.env.depth(bottom[None], np.array([0.5]))
    assert np.isfinite(depth[0])


def test_mixed_event_is_labelled_mixed():
    cfg, world, _ = make()
    spec = make_spec("external_touch_during_movement", np.random.default_rng(1), world, cfg.p("interventions"))
    world.apply_intervention(spec)
    _, truth = world.step(MotorCommand(np.full(8, 0.5, np.float32)))
    assert truth.intervention == "external_touch_during_movement"


def test_session_restores_world_and_agent():
    cfg, world, agent = make()
    w_before = world.state_dict()
    a_before = agent.state_dict()
    P = dict(cfg.p("interventions"))
    P["session_steps"] = 300
    rec = run_session(agent, world, np.random.default_rng(0), P)
    assert len(rec["E"]) == 300 and (rec["label"] != "").any()
    w_after = world.state_dict()
    for k in ("q", "v"):
        np.testing.assert_array_equal(w_before[k], w_after[k])
    assert w_before["rng_noise"] == w_after["rng_noise"]
    np.testing.assert_array_equal(agent.state_dict()["body_map"]["w"], a_before["body_map"]["w"])
    np.testing.assert_array_equal(agent.state_dict()["predictor"]["action"]["W"]["1"],
                                  a_before["predictor"]["action"]["W"]["1"])
