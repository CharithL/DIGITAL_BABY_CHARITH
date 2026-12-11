"""S3 revision (review section 2): gated touch learning, split maps, skin-wave protomap."""
import ast
import dataclasses
import inspect
import re
from pathlib import Path

import numpy as np
import pytest

from charith.baby.stage0.agent import spontaneous
from charith.baby.stage0.agent.spontaneous import SkinWaves
from _legacy import load_config   # revision-1 mechanisms: revision 2 pinned off
from charith.baby.stage0.evaluator.probes import body_map_probe
from charith.baby.stage0.learner.agent import Stage0Agent
from charith.baby.stage0.seeds import SeedTree
from charith.baby.stage0.types import AUDIO_FRAME, VISUAL_SHAPE, Observation, ReflexWiring
from charith.baby.stage0.world.world import World


def make_agent(seed=101, **over):
    cfg = load_config(overrides={"total_steps": 5000, **over})
    world = World(cfg, SeedTree(seed).subtree("world"))
    obs, _ = world.reset()
    agent = Stage0Agent(cfg, SeedTree(seed).subtree("agent"), wiring=world.wiring())
    return cfg, world, agent, obs


def obs_of(t, touch, proprio):
    return Observation(t, np.asarray(touch, np.float32), np.asarray(proprio, np.float32),
                       np.zeros(AUDIO_FRAME, np.float32), np.zeros(VISUAL_SHAPE, np.float32))


def _feed(agent, touches, rng):
    for t, touch in enumerate(touches):
        agent.observe(obs_of(t, touch, rng.uniform(-0.5, 0.5, 16)))


# --- maps and the touch gate ----------------------------------------------------------------
def test_split_and_joint_maps_have_the_right_inputs():
    _, _, split, _ = make_agent(body_map_input="split")
    assert split.body_map.n_in == 48 and split.position_map.n_in == 16 and split.body_map.n == 64
    _, _, joint, _ = make_agent(body_map_input="joint")
    assert joint.body_map.n_in == 64 and joint.position_map is None


def test_touch_gate_stops_touch_learning_without_touch():
    _, _, agent, _ = make_agent(body_map_input="split", touch_protomap=False)
    rng = np.random.default_rng(0)
    _feed(agent, [np.zeros(48)] * 50, rng)                       # settle the running means
    w_touch, w_pos = agent.body_map.w.copy(), agent.position_map.w.copy()
    _feed(agent, [np.zeros(48)] * 200, rng)                      # no touch: only posture changes
    np.testing.assert_array_equal(agent.body_map.w, w_touch)
    assert not np.array_equal(agent.position_map.w, w_pos)
    touch = np.zeros(48)
    touch[[3, 4]] = 0.4
    _feed(agent, [touch], rng)
    assert not np.array_equal(agent.body_map.w, w_touch) and agent.touch_steps == 1


def test_joint_gate_moves_only_position_weights_without_touch():
    _, _, agent, _ = make_agent(body_map_input="joint", touch_protomap=False)
    rng = np.random.default_rng(1)
    _feed(agent, [np.zeros(48)] * 50, rng)
    w = agent.body_map.w.copy()
    _feed(agent, [np.zeros(48)] * 200, rng)
    np.testing.assert_array_equal(agent.body_map.w[:, :48], w[:, :48])
    assert not np.array_equal(agent.body_map.w[:, 48:], w[:, 48:])


def test_joint_probe_holds_posture_at_its_running_mean():
    _, _, agent, _ = make_agent(body_map_input="joint", touch_protomap=False)
    rng = np.random.default_rng(2)
    _feed(agent, [rng.uniform(0, 0.3, 48) * (rng.random(48) < 0.1) for _ in range(300)], rng)
    T = rng.uniform(0, 0.5, (5, 48))
    held = agent.body_map_distances(T, None)
    np.testing.assert_allclose(held, agent.body_map_distances(T, agent.sense.proprio.mean))
    assert not np.allclose(held, agent.body_map_distances(T, agent.sense.proprio.mean + 0.5))
    only = agent.body_map_distances(T, None, touch_only=True)
    assert only.shape == held.shape and not np.allclose(only, held)


# --- the wave generator never gets segment or region ids --------------------------------------
FORBIDDEN = re.compile(r"region|segment|\bseg\b|SEG_|Truth|label|limb|REGIONS", re.IGNORECASE)


def _skin_waves_source() -> str:
    tree = ast.parse(Path(spontaneous.__file__).read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SkinWaves")
    body = [n for n in node.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
    return "\n".join(ast.unparse(n) for n in body)          # code only, docstring left out


def test_wave_generator_gets_no_segment_or_region_ids():
    params = list(inspect.signature(SkinWaves.__init__).parameters)
    assert params == ["self", "positions", "P", "rng"]
    assert not FORBIDDEN.search(_skin_waves_source())
    assert {f.name for f in dataclasses.fields(ReflexWiring)} == {"cheek", "skin_positions"}
    _, world, agent, _ = make_agent()
    pos = agent.wiring.skin_positions
    assert pos.shape == (48, 2) and pos.dtype.kind == "f"
    np.testing.assert_allclose(pos, world.receptor_positions_at(world.reference_posture()))
    with pytest.raises(ValueError):
        SkinWaves(np.c_[pos, world.receptor_region], load_config().p("protomap"), np.random.default_rng(0))


def test_waves_depend_only_on_skin_geometry():
    _, _, agent, _ = make_agent()
    P = load_config().p("protomap")
    pos = agent.wiring.skin_positions
    c, s = np.cos(0.7), np.sin(0.7)
    moved = pos @ np.array([[c, -s], [s, c]]) + np.array([5.0, -3.0])     # rigid motion
    a = SkinWaves(pos, P, np.random.default_rng(3))
    b = SkinWaves(moved, P, np.random.default_rng(3))
    A = np.array([a.step() for _ in range(400)])
    B = np.array([b.step() for _ in range(400)])
    np.testing.assert_allclose(A, B, atol=1e-12)


def test_waves_start_anywhere_spread_locally_and_pause():
    _, _, agent, _ = make_agent()
    P = load_config().p("protomap")
    waves = SkinWaves(agent.wiring.skin_positions, P, np.random.default_rng(4))
    reach = float(P["max_radius"]) + 3.0 * float(P["width"])
    origins, silent = set(), 0
    for _ in range(3000):
        a = waves.step()
        if waves.origin < 0 and not a.any():
            silent += 1
        if a.any():
            o = waves.origin if waves.origin >= 0 else last
            assert np.all(waves.d[o][a > 0] <= reach)
            origins.add(o)
            last = o
    assert waves.waves > 100 and len(origins) > 30 and silent > 0


# --- the wave phase ---------------------------------------------------------------------------
def test_wave_phase_trains_only_the_touch_pathway_and_keeps_its_state():
    cfg, _, agent, _ = make_agent(params={"protomap": {"steps": 600}})
    w_touch, w_pos = agent.body_map.w.copy(), agent.position_map.w.copy()
    W_pred = agent.predictor.action.W[1].copy()
    assert agent.wave_phase() == 600 and agent.wave_phase() == 0     # runs once
    assert not np.array_equal(agent.body_map.w, w_touch)
    np.testing.assert_array_equal(agent.position_map.w, w_pos)
    np.testing.assert_array_equal(agent.predictor.action.W[1], W_pred)
    assert agent.wave_state is not None and agent.wave_state["agent"]["wave_steps"] == 600
    np.testing.assert_array_equal(agent.wave_state["body_map"]["w"], agent.body_map.w)
    assert agent.n_observed == 0 and agent.clock.t_last == -1
    _, _, off, _ = make_agent(touch_protomap=False)
    assert off.skin_waves is None and off.wave_phase() == 0 and off.wave_state is None


def test_waves_make_the_touch_prototypes_local_on_the_skin():
    """The mechanism (not the S3 claim, which held-out runs test): after the wave phase each
    unit's strongest receptors lie close together in the reference posture."""
    cfg, world, agent, _ = make_agent(params={"protomap": {"steps": 2000}})
    pos = agent.wiring.skin_positions

    def spread(w):
        top = np.argsort(-w, axis=1)[:, :3]
        return np.median([np.linalg.norm(pos[t][:, None] - pos[t][None], axis=-1).max() for t in top])

    before = spread(agent.body_map.w)
    agent.wave_phase()
    after = spread(agent.body_map.w)
    rand = np.median([np.linalg.norm(pos[t][:, None] - pos[t][None], axis=-1).max()
                      for t in np.random.default_rng(0).integers(48, size=(200, 3))])
    assert after < 0.5 * rand and after < 0.6 * before
    with agent.frozen():                     # the probe runs on the waves-only map
        res = body_map_probe(agent, world, np.random.default_rng(0), cfg.p("probes.body_map"))
    assert 0.0 <= res["single_part_fraction"] <= 1.0
