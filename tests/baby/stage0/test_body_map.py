"""S3: body map, three-factor gate, probe."""
import numpy as np
import pytest

from _legacy import load_config   # revision-1 mechanisms: revision 2 pinned off
from charith.baby.stage0.evaluator.probes import body_map_probe
from charith.baby.stage0.learner.agent import Stage0Agent
from charith.baby.stage0.learner.body_map import BodyMap
from charith.baby.stage0.learner.maturation import Maturation
from charith.baby.stage0.learner.modulator import Modulator
from charith.baby.stage0.seeds import SeedTree
from charith.baby.stage0.types import STATES, MotorCommand
from charith.baby.stage0.world.world import World


def cluster_stream(n_steps=10_000, k=6, seed=0, scale=0.18, spread=0.05):
    """Clusters at the scale of the real body-map input (total variance ~2, centre d2 ~4.6)."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(0.0, scale, (k, 64))
    labels = rng.integers(k, size=n_steps)
    return centres[labels] + rng.normal(0.0, spread, (n_steps, 64)), labels


def train(bmap, X, mat):
    for t, x in enumerate(X):
        age = t / len(X)
        bmap.step(x, 1.0, mat.m("touch", age), mat.plasticity("touch", age))


def test_map_recovers_synthetic_clusters():
    cfg = load_config()
    bmap = BodyMap(cfg, np.random.default_rng(1))
    X, labels = cluster_stream()
    train(bmap, X, Maturation(cfg))
    Xt, lt = cluster_stream(n_steps=3000, seed=0)
    winners = np.argmin(bmap.distances_batch(Xt), axis=1)
    owner = {}
    for u in np.unique(winners):
        owner[u] = np.bincount(lt[winners == u], minlength=6).argmax()
    purity = np.mean([owner[w] == l for w, l in zip(winners, lt)])
    assert purity > 0.95
    assert len(set(owner.values())) == 6


def sheet_stream(n_steps=10_000, seed=0, scale=0.7):
    """A continuous stream: points on a 2-D sheet embedded in the 64-D input space.

    (On widely separated clusters an additive usage penalty small enough for the real input cannot
    revive units stranded between clusters; the first S3 configuration showed that a penalty
    large enough to do so turns real learning into round-robin.)"""
    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(rng.normal(size=(64, 2)))[0].T
    uv = rng.uniform(-1.0, 1.0, (n_steps, 2)) * scale
    return uv @ basis + rng.normal(0.0, 0.02, (n_steps, 64))


def test_usage_homeostasis_keeps_every_unit_alive():
    shares = {}
    for homeostasis in (True, False):
        cfg = load_config(overrides={"homeostasis": homeostasis})
        bmap = BodyMap(cfg, np.random.default_rng(2))
        train(bmap, sheet_stream(seed=3), Maturation(cfg))
        shares[homeostasis] = bmap.wins / bmap.wins.sum()
    assert shares[True].min() >= 0.01
    assert shares[False].min() < 0.01                     # starved units without it
    assert shares[True].std() < shares[False].std()       # the penalty evens out usage


def test_learning_rate_floor_holds():
    cfg = load_config()
    mat = Maturation(cfg)
    floor = cfg.p("maturation.plasticity_floor")
    rates = [mat.plasticity("touch", a) for a in np.linspace(0.0, 3.0, 301)]
    assert min(rates) >= floor > 0
    assert rates[0] > 0.95 and rates[-1] == pytest.approx(floor, abs=1e-6)
    const = Maturation(load_config(overrides={"plasticity_schedule": False}))
    assert len({round(const.plasticity("touch", a), 12) for a in np.linspace(0, 1, 11)}) == 1


def test_three_factor_off_gives_unit_gate():
    off = Modulator(load_config(overrides={"three_factor": False, "surprise_modulation": True}))
    assert all(off.gain(s, surprise) == 1.0 for s in STATES for surprise in (0.0, 2.0))
    on = Modulator(load_config())
    gains = load_config().p("modulator.state_gain")
    assert all(on.gain(s, 5.0) == gains[s] for s in STATES)     # kappa = 0 until enabled


def _short_run(seed=1, steps=600, body_map_input="split"):
    cfg = load_config(overrides={"total_steps": 5000, "body_map_input": body_map_input})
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
    return cfg, world, agent


def _flat_equal(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_flat_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_flat_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return a.dtype == np.asarray(b).dtype and np.array_equal(a, b)
    return a == b


@pytest.mark.parametrize("body_map_input", ["split", "joint"])
def test_probe_leaves_the_agent_bit_identical(body_map_input):
    cfg, world, agent = _short_run(body_map_input=body_map_input)
    before = agent.state_dict()
    w_before = agent.body_map.w.copy()
    with agent.frozen():
        body_map_probe(agent, world, np.random.default_rng(0), cfg.p("probes.body_map"))
        body_map_probe(agent, world, np.random.default_rng(0), cfg.p("probes.body_map"), touch_only=True)
        obs, _ = world.sense()
        agent.observe(obs)                         # even a frozen observe changes nothing
    assert np.array_equal(agent.body_map.w, w_before)
    assert _flat_equal(agent.state_dict(), before)


@pytest.mark.parametrize("body_map_input", ["split", "joint"])
def test_probe_separates_ground_truth_maps(body_map_input):
    """The probe must pass a region-tuned map and reject a random and a cross-region map."""
    cfg, world, agent = _short_run(steps=3000, body_map_input=body_map_input)
    P = dict(cfg.p("probes.body_map"))
    P["shuffles"] = 40
    region = world.receptor_region
    pos = world.receptor_positions()
    rng = np.random.default_rng(0)
    background = agent.sense.touch.mean

    def unit(channels):
        # a unit tuned to a press on ``channels`` above the usual background, posture at its mean
        touch = background.copy()
        touch[channels] = np.clip(touch[channels] + 0.3, 0.0, 1.0)
        x = agent.sense.transform_batch(touch[None], agent.sense.proprio.mean)[0] * agent.sense.scale
        return x[:48] if agent.split else x

    def patch(r):
        members = np.flatnonzero(region == r)
        c = members[rng.integers(members.size)]
        return members[np.argsort(np.linalg.norm(pos[members] - pos[c], axis=1))[:3]]

    rest = [agent.body_map.w[i] for i in range(4)]
    agent.body_map.w = np.array([unit(patch(r)) for r in range(6) for _ in range(10)] + rest)
    tuned = body_map_probe(agent, world, np.random.default_rng(1), P)
    assert tuned["beats_null"] and tuned["single_part_fraction"] > 0.3
    agent.body_map.w = np.array([unit(np.r_[patch(0)[:2], patch(3)[:1]]) for _ in range(60)] + rest)
    double = body_map_probe(agent, world, np.random.default_rng(1), P)
    assert not double["beats_null"] and double["single_part_fraction"] < tuned["single_part_fraction"]
    agent.body_map.w = np.random.default_rng(2).normal(0, 0.3, agent.body_map.w.shape)
    assert not body_map_probe(agent, world, np.random.default_rng(1), P)["beats_null"]


def test_save_load_round_trip(tmp_path):
    _, _, agent = _short_run(steps=200)
    agent.save(tmp_path / "agent.npz")
    again = Stage0Agent.load(tmp_path / "agent.npz")
    assert _flat_equal(again.state_dict(), agent.state_dict())
    cmd_a = agent.act("active_sleep", 0.3)
    cmd_b = again.act("active_sleep", 0.3)
    np.testing.assert_array_equal(cmd_a.torque, cmd_b.torque)
    assert isinstance(cmd_a, MotorCommand)
