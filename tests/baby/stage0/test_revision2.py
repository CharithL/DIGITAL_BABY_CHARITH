"""Revision 2 (change log 33-40): realistic womb schedule, receptor adaptation, exposure ladder,
run-wide probe and the anticipation benchmark."""
from types import SimpleNamespace

import numpy as np
import pytest

from charith.baby.stage0.agent.clock import WombClock
from charith.baby.stage0.agent.motor import WombMotor
from charith.baby.stage0.config import ConfigError, load_config
from charith.baby.stage0.evaluator.anticipation import Anticipation
from charith.baby.stage0.evaluator.probes import body_map_probe, runwide_stimulus
from charith.baby.stage0.evaluator.truth import ContactStats
from charith.baby.stage0.exposure import ExposurePlan, age_of
from charith.baby.stage0.learner.agent import Stage0Agent
from charith.baby.stage0.log import load_steps
from charith.baby.stage0.run import run_stage0
from charith.baby.stage0.seeds import SeedTree
from charith.baby.stage0.types import AUDIO_FRAME, STATES, VISUAL_SHAPE, MotorCommand, Observation, Truth
from charith.baby.stage0.world.womb import tightness, wall_scale
from charith.baby.stage0.world.world import World

AS, QR, WL = STATES
RUNGS = {"R0": (16, 3125, 16, 50_000), "R1": (192, 30_000, 12, 5_760_000), "R2": (672, 30_000, 6, 20_160_000)}


def cfg_with(**over):
    return load_config(overrides={"exposure": "test", "total_steps": 400, **over})


# --- C: the exposure ladder ------------------------------------------------------------------
@pytest.mark.parametrize("rung", RUNGS)
def test_exposure_rungs(rung):
    n, steps, slots, total = RUNGS[rung]
    plan = ExposurePlan(load_config(overrides={"exposure": rung, "total_steps": total}), phase_hours=5.0)
    segs = list(plan)
    assert len(segs) == n and plan.total_steps == total and all(s.steps == steps for s in segs)
    assert [s.t0 for s in segs[:3]] == [0, steps, 2 * steps]
    assert segs[1].age == pytest.approx(1 / n) and segs[0].age == 0.0
    assert segs[1].hour == pytest.approx((5.0 + 24.0 / slots) % 24)
    assert sum(s.probe_after for s in segs) == 16                      # one checkpoint per week
    assert sum(s.logged for s in segs) == (n if rung == "R0" else 16)   # per-step logs bounded
    assert [s.week for s in segs if s.probe_after] == list(range(16))
    with pytest.raises(ValueError):
        ExposurePlan(load_config(overrides={"exposure": rung, "total_steps": total + 1}), 0.0)


def test_wall_scale_follows_the_declared_volumes():
    P = load_config().p("space")
    declared = {24: 1.000, 28: 0.968, 33: 0.945, 38: 0.934, 39: 0.931, 40: 0.920}
    for week, s in declared.items():
        assert wall_scale(week, P) == pytest.approx(s, abs=5e-4)
    grid = [wall_scale(w, P) for w in np.linspace(24, 40, 161)]
    assert all(a >= b - 1e-12 for a, b in zip(grid, grid[1:]))       # tightest at term
    assert tightness(24, P) == pytest.approx(0.0) and tightness(40, P) == pytest.approx(1.0)


# --- A: states ------------------------------------------------------------------------------------
def _clock(seed=1, **over):
    return WombClock(cfg_with(**over), SeedTree(seed).child("clock"))


@pytest.mark.parametrize("maternal", [False, True])
def test_clock_shares_by_regime(maternal):
    clock = _clock(maternal_day=maternal)
    counts = {"early": {s: 0 for s in STATES}, "late": {s: 0 for s in STATES}}
    t = 0
    for k in range(240):                                   # 10-min segments in both regimes
        age = (k % 120) / 120 * clock.switch_age if k < 120 else clock.switch_age + (k - 120) / 120 * (1 - clock.switch_age)
        clock.begin_segment(t, age, (k * 2.0) % 24)
        for _ in range(3000):
            state, _ = clock.tick(t)
            counts[clock.regime(age)][state] += 1
            t += 1
    early = {s: c / sum(counts["early"].values()) for s, c in counts["early"].items()}
    late = {s: c / sum(counts["late"].values()) for s, c in counts["late"].items()}
    assert early[AS] == pytest.approx(0.42, abs=0.03) and early[WL] == 0.0
    assert late[AS] == pytest.approx(0.60, abs=0.03)
    assert late[QR] == pytest.approx(0.30, abs=0.03) and late[WL] == pytest.approx(0.10, abs=0.03)


def test_clock_episode_means_and_wake_at_night():
    clock = _clock(maternal_day=True)
    per_min = 3000.0
    for age, state, minutes in ((0.1, AS, 42), (0.1, QR, 58), (0.9, AS, 60), (0.9, QR, 45), (0.9, WL, 30)):
        draws = [clock._duration(state, age) for _ in range(3000)]
        assert np.mean(draws) / per_min == pytest.approx(minutes, rel=0.03)
    assert clock.wake_probability(2.0) == 0.83 and clock.wake_probability(14.0) == 0.083
    night, day = clock.shares(0.9, 2.0)[WL], clock.shares(0.9, 14.0)[WL]
    share_at_night = 8 * night / (8 * night + 16 * day)
    assert share_at_night >= 0.80 and (8 * night + 16 * day) / 24 == pytest.approx(0.10, abs=0.01)
    assert _clock(maternal_day=False).wake_probability(2.0) == pytest.approx(1 / 3)


# --- A: movement ------------------------------------------------------------------------------
def _motor(**over):
    cfg = cfg_with(**over)
    clock = WombClock(cfg, SeedTree(3).child("clock"))
    return WombMotor(cfg, SeedTree(3).subtree("motor"), clock)


def test_twitches_only_in_active_sleep_at_the_declared_rate():
    m = _motor(weak_early_muscle=False)
    n = 50_000                                             # 1,000 s of active sleep
    tw = bo = 0
    for _ in range(n):
        m.step(AS, 0.5)
        tw += m.last_onsets
        bo += m.last_bouts
    assert tw == pytest.approx(0.5 * 1000, rel=0.1) and bo == pytest.approx(0.05 * 1000, rel=0.35)
    quiet = [m.step(QR, 0.5) for _ in range(5000)]
    assert not np.any(quiet) and m.last_onsets == 0


def test_general_movements_get_longer_and_never_occur_in_quiet():
    m = _motor(weak_early_muscle=False, maternal_day=False)
    lengths = {}
    for age in (0.0, 1.0):
        runs, cur = [], 0
        for _ in range(120_000):
            m.step(WL, age)
            if m.gm_active:
                cur += 1
            elif cur:
                runs.append(cur)
                cur = 0
        lengths[age] = np.mean(runs) * 0.02
    assert lengths[0.0] == pytest.approx(3.0, rel=0.15) and lengths[1.0] == pytest.approx(9.0, rel=0.15)
    m.step(QR, 0.5)
    assert not m.gm_active


@pytest.mark.parametrize("age", [0.05, 0.95])
def test_movement_presence_follows_f_of_g(age):
    cfg = cfg_with(maternal_day=False)
    clock = WombClock(cfg, SeedTree(5).child("clock"))
    m = WombMotor(cfg, SeedTree(5).subtree("motor"), clock)
    moving = total = 0
    t = 0
    for k in range(80):
        clock.begin_segment(t, age, 0.0)
        m.begin_segment(age, 0.0)
        for _ in range(3000):
            state, _ = clock.tick(t)
            moving += bool(np.any(m.step(state, age, 0.0)))
            total += 1
            t += 1
    assert moving / total == pytest.approx(m.presence_target(age), abs=0.02)


# --- A: breathing, walking, night ------------------------------------------------------------
def _world(seed=1, **over):
    cfg = cfg_with(**over)
    w = World(cfg, SeedTree(seed).subtree("world"))
    w.reset()
    return w


def test_breathing_from_28_weeks_at_0_8_hz_for_37_percent():
    P = load_config().p("breathing")
    assert (P["on_min"], P["off_min"], P["rate_hz"]) == (10.0, 17.0, 0.8)
    # the on share depends only on the ratio of the mean episode lengths: shrink both 100x
    # (same ratio) so a short test sees ~500 episodes instead of 5
    w = _world(params={"breathing": {"on_min": 0.1, "off_min": 0.17}})
    w.dev_age = age_of(26.0)
    w._advance_rhythms()
    assert not w.breath_on
    w.dev_age = age_of(30.0)
    on = rises = 0
    prev, peak, prev_on = 0.0, 0.0, False
    n = 400_000
    for _ in range(n):
        w._advance_rhythms()
        w.time_s += w.dt_s
        on += w.breath_on
        peak = max(peak, abs(w.breath_signal))
        if w.breath_on and prev_on and prev <= 0.0 < w.breath_signal:   # crossings within an episode
            rises += 1
        prev, prev_on = w.breath_signal, w.breath_on
    assert on / n == pytest.approx(10 / 27, abs=0.03)
    assert rises / (on * w.dt_s) == pytest.approx(0.8, rel=0.05)
    assert 0.0099 < peak <= 0.01 + 1e-12


def test_walking_by_day_and_left_side_at_night():
    assert load_config().p("maternal.walk_on_min") == 5.0
    w = _world(params={"maternal": {"walk_on_min": 0.05}})   # same 15% share, ~600 bouts
    w.hour = 14.0
    walk = 0
    n = 300_000
    for _ in range(n):
        w._advance_rhythms()
        walk += w.walk_on
    assert walk / n == pytest.approx(0.15, abs=0.03)
    w.hour = 2.0
    w._advance_rhythms()
    assert not w.walk_on and w._frame_offset()[0] == pytest.approx(w.drift[0] + 0.15)
    assert _world(maternal_day=False).maternal is None


# --- B: receptor adaptation, timing shuffle -----------------------------------------------------
def test_adaptation_transients_and_sustained_fifteen_percent():
    w = _world(receptor_slow_adaptation=False, params={"adaptation": {"tau_steps": 100}})   # entry 36
    p = np.zeros(48)
    p[5] = 0.5
    first = w._receptor_output(p, update=True)[5]
    assert first == pytest.approx(0.5 - 0.005 + 0.15 * 0.005)
    for _ in range(3000):
        out = w._receptor_output(p, update=True)
    assert out[5] == pytest.approx(0.075, abs=1e-3)
    release = w._receptor_output(np.zeros(48), update=True)[5]
    assert release > 0.45                                           # an off transient
    w.adapt_state = np.full(48, 0.2)
    quiet = w._receptor_output(np.full(48, 0.2), update=True)
    assert np.all(quiet == 0.0)                                      # 0.15 x 0.2 = 0.03 < threshold


def test_slow_adaptation_signals_only_pressure_above_a_slow_baseline():
    """Change log 48: steady pressure fades below threshold over the slow time constant; onsets,
    releases and a rise above the slow baseline are still signalled."""
    w = _world()
    tau, slow = w.adapt["tau"], w.adapt["slow_tau"]
    assert slow == 1500
    p = np.zeros(48)
    p[5] = 0.8
    first = w._receptor_output(p, update=True)[5]
    assert tau == 25
    a1 = 0.8 / tau
    assert first == pytest.approx(0.8 - a1 + 0.15 * max(a1 - 0.8 / slow, 0.0))   # onset transient
    for _ in range(3000):                                            # 2 slow time constants
        held = w._receptor_output(p, update=True)[5]
    a, b = w.adapt_state[5], w.slow_state[5]
    assert 0.0 < 0.15 * (min(0.8, a) - b) < 0.05 and held == 0.0     # faded below the 0.05 threshold
    w.adapt_state[:] = 0.2                                           # adapted to 0.2, then pressed to 1.0
    w.slow_state[:] = 0.2
    p[5] = 1.0                                                       # a rise above the slow baseline
    for _ in range(150):
        rise = w._receptor_output(p, update=True)[5]
    a, b = w.adapt_state[5], w.slow_state[5]
    assert rise == pytest.approx(abs(1.0 - a) + 0.15 * (a - b)) and rise > 0.1
    release = w._receptor_output(np.zeros(48), update=True)[5]
    assert release > 0.9                                             # off transient kept
    with pytest.raises(ConfigError):
        cfg_with(receptor_adaptation=False)                          # slow needs the fast stage


def test_slow_adaptation_starts_a_segment_adapted():
    w = _world()
    w.begin_segment(0.9, 3.0)
    np.testing.assert_array_equal(w.slow_state, w.adapt_state)


def test_adaptation_changes_receptor_output_not_physical_contact():
    a, b = _world(seed=2), _world(seed=2, receptor_adaptation=False, receptor_slow_adaptation=False)
    for w in (a, b):
        w.begin_segment(0.5, 3.0)
    cmd = MotorCommand(np.full(8, 0.3, np.float32))
    differs = False
    for _ in range(60):
        oa, ta = a.step(cmd)
        ob, tb = b.step(cmd)
        np.testing.assert_array_equal(ta.contact_source, tb.contact_source)
        np.testing.assert_array_equal(ta.extra["pressure"], tb.extra["pressure"])
        differs |= not np.array_equal(oa.touch, ob.touch)
    assert differs


def test_timing_shuffle_delays_each_channel():
    w = _world(touch_timing_shuffle=True, params={"timing_shuffle": {"L": 5}})
    assert w.delays.min() >= 5 and w.delays.max() <= 20 and len(set(w.delays.tolist())) > 5
    w.begin_segment(0.5, 3.0)
    hist, seen = [], []
    cmd = MotorCommand(np.full(8, 0.4, np.float32))
    for t in range(80):
        if t == 45:                                         # the delayed stream runs on across a jump
            w.begin_segment(0.7, 9.0)
        obs, truth = w.step(cmd)
        hist.append(truth.extra["receptor_output"])
        seen.append(obs.touch)
    for t in range(30, 80):
        expect = np.array([hist[t - d][i] for i, d in enumerate(w.delays)], np.float32)   # observations are float32
        np.testing.assert_array_equal(seen[t], expect)


def test_contact_episodes_end_at_a_segment_start():
    region = np.repeat(np.arange(6), 8)
    on = np.zeros(48, np.int64)
    on[[0, 9]] = 1                                          # a head and a torso receptor on the wall
    stats = ContactStats()
    touched = Truth(region, on, extra={"pressure": on * 0.3})
    for _ in range(5):
        stats.update(touched)
    stats.begin_segment()                                   # the jump closes both episodes, censored
    for _ in range(3):
        stats.update(touched)
    eps, cut = stats.episode_lengths()
    assert eps[0].tolist() == [5, 3] and eps[1].tolist() == [5, 3] and cut[0].all() and cut[1].all()
    assert stats.onsets == 0                                # neither a run's nor a segment's first step is an onset
    stats.update(Truth(region, on * 0, extra={"pressure": on * 0.0}))
    stats.update(touched)                                   # a release and a new touch within the segment
    assert stats.onsets == 2
    eps, cut = stats.episode_lengths()                      # 3 completed by the release, then 1 open
    assert eps[0].tolist() == [3, 5, 1] and cut[0].tolist() == [False, True, True]


def test_timing_shuffle_prefill_fills_every_channel():
    w = _world(touch_timing_shuffle=True, params={"timing_shuffle": {"L": 5}})
    need = w.delay_prefill_steps()
    assert need == int(w.delays.max()) and not w.delay_line_full        # reset wrote one output
    hist = [w.receptor_output.copy()]
    cmd = MotorCommand(np.full(8, 0.4, np.float32))
    for _ in range(need):
        hist.append(w.step(cmd)[1].extra["receptor_output"])
    assert w.delay_line_full and w.delay_prefill_steps() == 0
    obs, _ = w.sense()                                      # a read without a step: every slot written
    expect = np.array([hist[len(hist) - 1 - d][i] for i, d in enumerate(w.delays)], np.float32)
    np.testing.assert_array_equal(obs.touch, expect)


def test_timing_shuffle_run_prefills_before_the_first_observation(tmp_path):
    over = {"touch_timing_shuffle": True,
            "params": {"timing_shuffle": {"L": 5}, "interventions": {"session_steps": 200},
                       "probes": {"body_map": {"shuffles": 5}}}}
    run_stage0(cfg_with(**over), seed=4, out_dir=tmp_path / "run")
    events = (tmp_path / "run" / "events.jsonl").read_text(encoding="utf-8")
    assert events.count('"type":"delay_prefill"') == 1


def test_timing_shuffle_needs_the_ladder():
    with pytest.raises(ConfigError):
        load_config(overrides={"touch_timing_shuffle": True, "exposure": "legacy", "total_steps": 100})


# --- the agent: touch pathway, waves, segments ------------------------------------------------------
def _agent(seed=7, **over):
    cfg = cfg_with(**over)
    world = World(cfg, SeedTree(seed).subtree("world"))
    obs, _ = world.reset()
    return cfg, world, Stage0Agent(cfg, SeedTree(seed).subtree("agent"), wiring=world.wiring()), obs


def _obs(t, touch):
    return Observation(t, np.asarray(touch, np.float32), np.zeros(16, np.float32),
                       np.zeros(AUDIO_FRAME, np.float32), np.zeros(VISUAL_SHAPE, np.float32))


def test_waves_fade_and_enter_only_in_active_sleep():
    _, _, agent, _ = _agent()
    assert agent.touch_norm is not agent.sense.touch and agent.wave_phase() == 0
    assert agent.wave_rate(0.0) == 1.0 and agent.wave_rate(age_of(35.0)) == 0.0
    assert agent.wave_rate(age_of(29.5)) == pytest.approx(0.5)
    agent.state, agent.age = QR, 0.0
    assert not any(agent.touch_pathway_input(np.zeros(48)).any() for _ in range(300))
    agent.state = AS
    assert any(agent.touch_pathway_input(np.zeros(48)).any() for _ in range(300))
    agent.age = age_of(36.0)
    assert not any(agent.touch_pathway_input(np.zeros(48)).any() for _ in range(300))


def test_waves_only_feeds_the_touch_map_only_waves():
    _, _, agent, _ = _agent(waves_only=True)
    agent.state, agent.age = QR, 0.0
    touch = np.zeros(48)
    touch[[2, 9]] = 0.6
    for t in range(200):
        agent.observe(_obs(t, touch))
    assert np.allclose(agent.touch_norm.mean, 0.0)                 # no receptor output reached it
    assert agent.sense.touch.mean[2] > 0.3                          # the forward model's normaliser did


def test_begin_segment_redraws_state_and_keeps_learning():
    cfg, world, agent, obs = _agent()
    agent.observe(obs)
    for t in range(150):
        state, age = agent.clock.tick(t)
        cmd = agent.act(state, age)
        agent.cache_predictions(cmd)
        agent.observe(world.step(cmd)[0])
    w_touch = agent.body_map.w.copy()
    W1 = agent.predictor.action.W[1].copy()
    agent.begin_segment(150, 0.7, 13.0)
    assert all(len(q) == 0 for q in agent.predictor.action.queue.values())
    assert agent.clock.age(150) == 0.7 and agent.clock.hour(150) == 13.0
    np.testing.assert_array_equal(agent.body_map.w, w_touch)
    np.testing.assert_array_equal(agent.predictor.action.W[1], W1)


# --- D: the run-wide probe passes its ground-truth test ------------------------------------------
def test_runwide_probe_separates_ground_truth_maps():
    cfg, world, agent, _ = _agent(seed=11)
    rng = np.random.default_rng(0)
    for t in range(400):                                   # a realistic touch normaliser
        touch = np.where(rng.random(48) < 0.05, rng.uniform(0.05, 0.4, 48), 0.0)
        agent.state = QR
        agent.observe(_obs(t, touch))
    P = dict(cfg.p("probes.body_map"))
    P["shuffles"] = 40
    match = runwide_stimulus({"pressure_all": 0.2, "patch_all": 3.0})
    region, pos = world.receptor_region, world.receptor_positions()

    def proto(channels):
        t = np.zeros(48)
        t[channels] = 0.3
        tn = agent.touch_norm
        z = np.clip((t - tn.mean) / np.sqrt(max(tn.pooled_var(), tn.floor)), -agent.sense.clip, agent.sense.clip)
        return z * agent.sense.scale[:48]

    def patch(r):
        members = np.flatnonzero(region == r)
        c = members[rng.integers(members.size)]
        return members[np.argsort(np.linalg.norm(pos[members] - pos[c], axis=1))[:3]]

    rest = [agent.body_map.w[i] for i in range(4)]
    agent.body_map.w = np.array([proto(patch(r)) for r in range(6) for _ in range(10)] + rest)
    tuned = body_map_probe(agent, world, np.random.default_rng(1), P, match)
    assert tuned["beats_null"] and tuned["single_part_fraction"] > 0.3
    assert len(set(tuned["pressure"])) == 1 and len(set(tuned["patch"])) == 1
    agent.body_map.w = np.array([proto(np.r_[patch(0)[:2], patch(3)[:1]]) for _ in range(60)] + rest)
    assert not body_map_probe(agent, world, np.random.default_rng(1), P, match)["beats_null"]
    agent.body_map.w = np.random.default_rng(2).normal(0, 0.3, agent.body_map.w.shape)
    assert not body_map_probe(agent, world, np.random.default_rng(1), P, match)["beats_null"]


# --- D: the anticipation benchmark ------------------------------------------------------------------
class FakePredictor:
    def __init__(self):
        self.action = SimpleNamespace(last_pred={})
        self.twin = SimpleNamespace(last_pred={})


def test_anticipation_index_on_a_synthetic_stream():
    P = dict(load_config().p("anticipation"))
    P["latency"] = 5
    ant, blind = Anticipation(P), Anticipation(P)          # blind: the forward model off
    ant.begin_segment(0)
    blind.begin_segment(0)
    fp = FakePredictor()
    region = np.repeat(np.arange(6), 8)
    rng = np.random.default_rng(0)
    contact_at, move_at, ramp = set(), set(), {}
    t = 40
    for k in range(60):                                    # 30 contacts, 30 movements without contact
        move_at.add(t)
        if k % 2 == 0:
            contact_at.add(t + 5)
            for s in range(t - 15, t + 6):
                ramp[s] = (s - (t - 15)) * 0.1             # predicted face touch rises before contact
        t += 80
    hh = False
    for s in range(t + 40):
        level = ramp.get(s, 0.0)
        pred = np.zeros(64)
        pred[:48][region == 0] = level
        fp.action.last_pred = {d: pred for d in (1, 3, 10)}
        fp.twin.last_pred = {d: np.zeros(64) for d in (1, 3, 10)}
        if s in contact_at:
            hh = True
        elif any(s == c + 4 for c in contact_at):
            hh = False
        arm = any(m <= s < m + 8 for m in move_at)
        truth = SimpleNamespace(receptor_region=region,
                                extra={"hand_head": hh, "hand_head_gap": -0.1 if hh else 1.0 + rng.random(),
                                       "torque": np.r_[np.full(4, 0.3 if arm else 0.0), np.zeros(4)], "week": 30.0})
        ant.update(s, truth, fp)
        blind.update(s, truth, None)
    out = ant.summary()
    assert out["n_events"] == 30 and out["n_controls"] == 30 and out["latency_median"] == 5
    off = blind.summary()                                  # latencies need Truth only; scores need predictions
    assert off["latency_median"] == 5 and off["latency_n"] == 30 and off["n_events"] == off["n_controls"] == 0
    row = next(r for r in out["by_horizon"]["3"] if r["events"])
    assert row["action_index"] > 0.9 and row["twin_index"] == 0.0


# --- end to end --------------------------------------------------------------------------------------
def test_ladder_run_end_to_end(tmp_path):
    over = {"params": {"interventions": {"session_steps": 200}, "probes": {"body_map": {"shuffles": 5}},
                       "log": {"receptor_output": True}}}
    res = run_stage0(cfg_with(**over), seed=3, out_dir=tmp_path / "run")
    m = res["metrics"]
    assert len(m["probes"]) == 16 and m["exposure"]["rung"] == "test"
    assert {"schedule", "anticipation", "receptor_contacts"} <= set(m)
    assert m["schedule"]["twitch_onsets_outside_active_sleep"] == 0
    assert "body_map_per_region" in m["final"] and len(set(m["final"]["body_map"]["pressure"])) == 1
    events = (tmp_path / "run" / "events.jsonl").read_text(encoding="utf-8")
    assert events.count('"type":"segment"') == 16
    assert load_steps(tmp_path / "run")["receptor_output"].shape == (400, 48)   # the test rung logs every step
