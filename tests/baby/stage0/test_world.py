"""S1: grid womb, body and senses."""
import numpy as np
import pytest

from _legacy import load_config   # revision-1 mechanisms: revision 2 pinned off
from charith.baby.stage0.learner.agent import Stage0Agent
from charith.baby.stage0.seeds import SeedTree
from charith.baby.stage0.types import MotorCommand
from charith.baby.stage0.world.world import World

ENVS = ("womb", "womb_rigid", "bed", "open")


def make(env="womb", seed=1, **flags):
    cfg = load_config(overrides={"environment": env, "total_steps": 5000, **flags})
    world = World(cfg, SeedTree(seed).subtree("world"))
    obs, truth = world.reset()
    agent = Stage0Agent(cfg, SeedTree(seed).subtree("agent"), wiring=world.wiring())
    return world, agent, obs, truth


def drive(world, agent, steps, age=None):
    for t in range(steps):
        state, a = agent.clock.tick(t)
        yield world.step(agent.act(state, a if age is None else age))


@pytest.mark.parametrize("env", ENVS)
def test_physics_sanity(env):
    world, agent, _, _ = make(env)
    b = world.body
    for obs, _ in drive(world, agent, 1500, age=1.0):
        assert np.all(np.isfinite(b.q)) and np.all(np.isfinite(b.v))
        assert np.all(b.q >= b.lo - 1e-9) and np.all(b.q <= b.hi + 1e-9)
        assert np.all((obs.touch >= 0) & (obs.touch <= 1)) and np.all(np.abs(obs.proprio) <= 1)


@pytest.mark.parametrize("env", ENVS)
def test_zero_torque_kinetic_energy_decays(env):
    world, _, _, _ = make(env)
    b = world.body
    b.v = np.random.default_rng(0).normal(0.0, 1.0, 8)
    ke0 = b.kinetic_energy()
    ke = []
    for _ in range(400):
        world.step(MotorCommand.zero())
        ke.append(b.kinetic_energy())
    assert np.mean(ke[-50:]) < 0.01 * ke0
    assert max(ke[-200:]) < 0.1 * ke0


def _cheek_pose(world, angle_deg=-30.0, depth=0.25):
    """Right-arm pose that puts the hand into the right cheek (grid search over joint space)."""
    b = world.body
    ang = np.deg2rad(angle_deg)
    target = b.head_c + (b.head_r + b.limb_radius[1] - depth) * np.array([np.cos(ang), np.sin(ang)])
    best, best_q = np.inf, None
    for s in np.linspace(b.lo[2], b.hi[2], 181):
        for e in np.linspace(b.lo[3], b.hi[3], 109):
            q = b.q.copy()
            q[2], q[3] = s, e
            _, T = b.kinematics(q)
            d = np.linalg.norm(T[1] - target)
            if d < best:
                best, best_q = d, q
    assert best < 0.05
    return best_q


@pytest.mark.parametrize("self_contact", [True, False])
def test_hand_to_face_is_a_double_touch(self_contact):
    world, _, _, _ = make("open", self_contact=self_contact)
    world.body.q = _cheek_pose(world)
    obs, truth = world.sense()
    on_self = (truth.contact_source == 2) & (obs.touch > 0)
    regions = set(truth.receptor_region[on_self].tolist())
    if self_contact:
        assert {0, 3} <= regions          # head (cheek) and right arm both feel it
        assert obs.touch[world.wiring().cheek].max() > 0
    else:
        assert not on_self.any()


def test_receptor_order_is_permuted_per_seed():
    w1, _, _, t1 = make(seed=1)
    w2, _, _, t2 = make(seed=2)
    assert not np.array_equal(w1.perm, w2.perm)
    assert not np.array_equal(t1.receptor_region, t2.receptor_region)
    for w, t in ((w1, t1), (w2, t2)):
        np.testing.assert_array_equal(t.receptor_region, w.skin.region[w.perm])
        assert np.bincount(t.receptor_region, minlength=6).tolist() == [10, 6, 9, 9, 7, 7]
        assert int(w.wiring().cheek.sum()) == 4
        assert set(t.receptor_region[w.wiring().cheek].tolist()) == {0}


def _onsets(env, seed, steps=3000, age=0.5):
    world, agent, obs, _ = make(env, seed=seed)
    prev, total = obs.touch > 0, 0
    for obs, _ in drive(world, agent, steps, age=age):
        active = obs.touch > 0
        total += int((active & ~prev).sum())
        prev = active
    return total


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_womb_gives_more_contact_than_bed(seed):
    assert _onsets("womb", seed) > _onsets("bed", seed)


def test_soft_wall_pressure_is_graded_rigid_is_binary():
    seen = {}
    for env in ("womb", "womb_rigid"):
        world, agent, _, _ = make(env)
        values = []
        for obs, truth in drive(world, agent, 3000, age=1.0):
            values += obs.touch[truth.contact_source == 1].tolist()
        seen[env] = np.array(values)
    assert seen["womb"].size and seen["womb_rigid"].size
    assert np.mean((seen["womb"] > 0.01) & (seen["womb"] < 0.99)) > 0.5
    assert set(np.unique(seen["womb_rigid"]).tolist()) == {1.0}


def _norm_angles(world, q):
    b = world.body
    return 2.0 * (q - b.lo) / (b.hi - b.lo) - 1.0


def test_proprioception_arrives_one_step_late():
    world, agent, _, truth = make("womb")
    prev_q = truth.extra["q"]
    errs_delayed, errs_now = [], []
    for obs, truth in drive(world, agent, 400, age=1.0):
        errs_delayed.append(np.abs(obs.proprio[:8] - _norm_angles(world, prev_q)).max())
        errs_now.append(np.abs(obs.proprio[:8] - _norm_angles(world, truth.extra["q"])).max())
        prev_q = truth.extra["q"]
    assert max(errs_delayed) < 0.06                    # noise sd 0.01
    assert np.mean(errs_now) > np.mean(errs_delayed)


def test_pairing_shuffle_delays_proprioception():
    world, agent, _, truth = make("womb", pairing_shuffle=True)
    lo, hi = load_config().p("proprio.pairing_shuffle_offset")
    assert lo <= world.pair_offset <= hi
    lag = world.pair_offset + world.delay
    history = [truth.extra["q"]]
    for i, (obs, truth) in enumerate(drive(world, agent, lag + 60, age=1.0)):
        history.append(truth.extra["q"])
        if i >= lag:
            target = _norm_angles(world, history[-1 - lag])
            assert np.abs(obs.proprio[:8] - target).max() < 0.06
