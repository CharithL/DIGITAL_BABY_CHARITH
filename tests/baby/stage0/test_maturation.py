"""S6: maturation clocks, separable dials, E/I regimes, raw map input never attenuated."""
import sys
from pathlib import Path

import numpy as np
import pytest

from _legacy import load_config   # revision-1 mechanisms: revision 2 pinned off
from charith.baby.stage0.learner.agent import Stage0Agent
from charith.baby.stage0.learner.maturation import SENSES, Maturation
from charith.baby.stage0.seeds import SeedTree
from charith.baby.stage0.world.world import World

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import stage0_ei_sweep  # noqa: E402

AGES = np.linspace(0.0, 1.0, 11)
DIALS = {"inhibition_maturation": "inhibition", "gain_schedule": "gain", "plasticity_schedule": "plasticity"}


def dial_values(mat, dial, sense):
    return [getattr(mat, dial)(sense, a) for a in AGES]


def test_sense_order_hearing_touch_vision():
    mat = Maturation(load_config())
    for a in (0.4, 0.6, 0.7):
        assert mat.m("hearing", a) >= mat.m("touch", a) >= mat.m("vision", a)
    assert mat.m("touch", 0.0) < 0.01 and mat.m("touch", 1.0) > 0.99


@pytest.mark.parametrize("flag", DIALS)
def test_dials_are_separable(flag):
    full = Maturation(load_config())
    off = Maturation(load_config(overrides={flag: False}))
    for sense in SENSES:
        for name in DIALS.values():
            if name == DIALS[flag]:
                vals = dial_values(off, name, sense)
                assert all(v == vals[0] for v in vals)                     # schedule removed
                assert dial_values(full, name, sense) != vals                # and it mattered
            else:
                assert dial_values(off, name, sense) == dial_values(full, name, sense)


def test_learning_rate_floor_holds_for_every_sense():
    cfg = load_config()
    mat = Maturation(cfg)
    floor = cfg.p("maturation.plasticity_floor")
    for sense in SENSES:
        assert min(dial_values(mat, "plasticity", sense)) >= floor


def test_sweep_classifies_immature_as_early_and_mature_as_late():
    ends = stage0_ei_sweep.schedule_endpoints(load_config())
    assert ends["m=0"][0] == "early"
    assert ends["m=1"][0] == "late"


def _run(steps, seed=4, **cfg_over):
    cfg = load_config(overrides={"total_steps": 2000, **cfg_over})
    world = World(cfg, SeedTree(seed).subtree("world"))
    obs, _ = world.reset()
    agent = Stage0Agent(cfg, SeedTree(seed).subtree("agent"), wiring=world.wiring())
    agent.observe(obs)
    for t in range(steps):
        state, age = agent.clock.tick(t)
        cmd = agent.act(state, age)
        agent.cache_predictions(cmd)
        obs, _ = world.step(cmd)
        agent.observe(obs)
    return agent


def test_attenuation_never_changes_what_the_maps_learn():
    a = _run(800, params={"orienting": {"attenuation": 0.0}})
    b = _run(800, params={"orienting": {"attenuation": 1.0}, "attribution": {"tau_E": -50.0}})
    np.testing.assert_array_equal(a.body_map.w, b.body_map.w)
    np.testing.assert_array_equal(a.predictor.action.W[1], b.predictor.action.W[1])


def test_settled_activity_replaces_the_gaussian_neighbourhood():
    lateral = _run(600, lateral_dynamics=True)     # S6 is parked: lateral dynamics are off by default
    gaussian = _run(600, lateral_dynamics=False)
    assert lateral.body_sheet.lateral is not None and gaussian.body_sheet.lateral is None
    assert not np.array_equal(lateral.body_map.w, gaussian.body_map.w)


def test_inhibition_maturation_changes_the_settled_response():
    agent = _run(50, lateral_dynamics=True)
    touch = np.zeros((4, 48))
    touch[np.arange(4), np.arange(4)] = 0.5
    proprio = np.zeros(16)
    early = agent.body_sheet.lateral.regime(agent.body_map_settling(touch, proprio, age=0.0))
    late = agent.body_sheet.lateral.regime(agent.body_map_settling(touch, proprio, age=1.0))
    assert early["active_fraction"].mean() > late["active_fraction"].mean()
    assert early["persistence"].mean() > late["persistence"].mean()
