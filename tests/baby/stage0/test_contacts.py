"""S1 revision: the continuous contact model (review section 1) and the collision model it replaces."""
import numpy as np
import pytest

from _legacy import load_config   # revision-1 mechanisms: revision 2 pinned off
from charith.baby.stage0.learner.agent import Stage0Agent
from charith.baby.stage0.seeds import SeedTree, rng_state
from charith.baby.stage0.types import MotorCommand
from charith.baby.stage0.world.contacts import SEG_REGION
from charith.baby.stage0.world.world import World


def make(env="womb", model="continuous", seed=101, steps=5000, **over):
    cfg = load_config(overrides={"environment": env, "contact_model": model, "total_steps": steps, **over})
    world = World(cfg, SeedTree(seed).subtree("world"))
    world.reset()
    return cfg, world


def test_spread_stays_within_one_segment():
    _, w = make()
    S = w.spread
    seg = w.skin.seg
    assert np.all(S[seg[:, None] != seg[None, :]] == 0.0)
    assert np.allclose(np.diag(S), 1.0) and np.allclose(S, S.T)
    assert np.all(w.wall_spread[seg[:, None] != w.wall_pt_seg[None, :]] == 0.0)
    assert np.all(w.wall_spread[~w.limb_receptor] == 0.0)
    # a neighbour on the same forearm gets part of the pressure, the upper arm none
    fore = np.flatnonzero((seg == 3))
    assert S[fore[0], fore[1]] > 0.3


def test_wall_tightens_with_age():
    cfg, w = make()
    lo, hi = cfg.p("contact.cramp")
    w.env.set_progress(0.0)
    assert w.env.cramp == pytest.approx(lo)
    w.env.set_progress(1.0)
    assert w.env.cramp == pytest.approx(hi) and hi < lo
    _, c = make(model="collision")
    c.env.set_progress(1.0)
    assert c.env.cramp == 1.0


def test_resting_limbs_read_above_threshold_when_cramped():
    """Rule 18 of the change log: light resting wall pressure is not removed by the threshold."""
    _, w = make()
    w.t = w.total_steps                       # 40 weeks: the wall is at its tightest
    zero = MotorCommand.zero()
    for _ in range(600):
        w.step(zero)
    obs, truth = w.sense()
    wall = truth.contact_source == 1
    limb = truth.receptor_region >= 2
    assert np.any(wall & limb & (obs.touch > w.touch_threshold))
    assert set(truth.receptor_region[wall].tolist()) >= {1, 2, 3, 4, 5}


def _drive(world, cfg, seed, steps):
    agent = Stage0Agent(cfg, SeedTree(seed).subtree("agent"), wiring=world.wiring())
    for t in range(steps):
        state, age = agent.clock.tick(t)
        yield world.step(agent.act(state, age))


def test_back_is_touched_most_of_the_time_in_the_womb_never_in_collision():
    cfg, w = make(steps=2000)
    torso = w.receptor_region == 1
    on = [obs.touch[torso].max() > 0 for obs, _ in _drive(w, cfg, 101, 1000)]
    assert np.mean(on) > 0.9
    cfg_c, c = make(model="collision", steps=2000)
    state0 = rng_state(c._rng_drift)
    on_c = [obs.touch[torso].max() > 0 for obs, truth in _drive(c, cfg_c, 101, 1000)
            if not np.any(truth.contact_source[torso] == 2)]
    assert not any(on_c)
    assert c.spread is None and c.back_mode is None and rng_state(c._rng_drift) == state0


def test_bed_mattress_presses_the_back_with_constant_pressure():
    cfg, w = make("bed")
    torso = w.receptor_region == 1
    expected = cfg.p("contact.back.bed_depth") / cfg.p("contact.full_depth")
    values = [obs.touch[torso] for obs, truth in _drive(w, cfg, 101, 300)
              if not np.any(truth.contact_source[torso] == 2)]
    assert np.allclose(np.array(values), expected)
    _, o = make("open")
    assert o.back_mode is None


def test_drift_moves_the_wall_slowly_and_is_restored_from_a_snapshot():
    cfg, w = make(steps=20000)
    zero = MotorCommand.zero()
    offsets = []
    for _ in range(3000):
        w.step(zero)
        offsets.append(w.env.offset.copy())
    offsets = np.array(offsets)
    step = np.abs(np.diff(offsets, axis=0)).max()
    assert 0.0 < step < 0.01                                   # slow, smooth
    assert offsets[1000:].std() > 0.2 * cfg.p("contact.drift.offset_sd")
    snap = w.state_dict()
    a = [w.step(zero)[0].touch.copy() for _ in range(50)]
    w.load_state_dict(snap)
    b = [w.step(zero)[0].touch.copy() for _ in range(50)]
    np.testing.assert_array_equal(np.array(a), np.array(b))


def test_segment_regions_are_consistent():
    _, w = make()
    np.testing.assert_array_equal(SEG_REGION[w.skin.seg], w.skin.region)
