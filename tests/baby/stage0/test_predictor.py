"""S4: forward model and its action-blind twin."""
import numpy as np
import pytest

from charith.baby.stage0.config import load_config
from charith.baby.stage0.learner.predictor import ForwardModel


def linear_system(steps=8000, seed=0, sparsity=0.08):
    """s_{t+1} = A s_t + B a_t + noise, with sparse twitch-like actions.

    Like the body's sensory vector, only 16 channels (the "proprioceptive" ones) are driven and
    carry most of the energy; the other 48 are quiet."""
    rng = np.random.default_rng(seed)
    A = np.zeros((64, 64))
    A[48:, 48:] = 0.9 * np.linalg.qr(rng.normal(size=(16, 16)))[0]
    B = np.zeros((64, 8))
    B[48:] = rng.normal(0.0, 0.6, (16, 8))
    s = np.zeros(64)
    S, Acts = [s.copy()], []
    for _ in range(steps):
        a = np.where(rng.random(8) < sparsity, rng.uniform(-1, 1, 8), 0.0)
        s = A @ s + B @ a + rng.normal(0.0, 0.05, 64)
        S.append(s.copy())
        Acts.append(a)
    return np.array(S), np.array(Acts)


def run_model(S, Acts, **flags):
    cfg = load_config(overrides=flags)
    fm = ForwardModel(cfg, np.random.default_rng(1))
    ea, et = [], []
    fm.observe(S[0], 0, learn=True)
    for t, a in enumerate(Acts):
        fm.cache(a, t)
        out = fm.observe(S[t + 1], t + 1, learn=True)
        if 1 in out["err_action"]:
            ea.append(np.mean(out["err_action"][1] ** 2))
            et.append(np.mean(out["err_twin"][1] ** 2))
    half = len(ea) // 2
    return np.mean(ea[half:]), np.mean(et[half:]), fm


@pytest.mark.parametrize("memory", ["delays", "reservoir"])
def test_action_model_beats_twin_on_linear_system(memory):
    S, Acts = linear_system()
    ea, et, _ = run_model(S, Acts, temporal_memory=memory)
    assert ea < 0.7 * et


def test_efference_shuffle_removes_the_advantage():
    S, Acts = linear_system()
    ea, et, fm = run_model(S, Acts, efference_shuffle=True)
    assert fm.shuffle_lag >= 200
    assert abs(ea - et) < 0.05 * et


def test_efference_copy_off_feeds_no_motor_input():
    cfg = load_config(overrides={"efference_copy": False})
    fm = ForwardModel(cfg, np.random.default_rng(1))
    assert not fm.motor_input(np.ones(8)).any()


def test_queue_releases_phi_only_when_the_target_exists():
    cfg = load_config()
    fm = ForwardModel(cfg, np.random.default_rng(1))
    fm.observe(np.zeros(64), 0, learn=True)
    fm.cache(np.zeros(8), 0)                     # predictions for obs 1, 3 and 10
    assert {d: [e[0] for e in fm.action.queue[d]] for d in (1, 3, 10)} == {1: [1], 3: [3], 10: [10]}
    out = fm.observe(np.ones(64), 1, learn=True)
    assert set(out["err_action"]) == {1}          # only the horizon-1 target has arrived
    assert len(fm.action.queue[3]) == 1 and len(fm.action.queue[10]) == 1
    for t in range(1, 10):
        fm.cache(np.zeros(8), t)
        out = fm.observe(np.ones(64), t + 1, learn=True)
        for d, q in fm.action.queue.items():
            assert all(target > t + 1 for target, _, _ in q)
    assert 10 in out["err_action"]


def test_predictions_never_depend_on_future_observations():
    S, Acts = linear_system(steps=400)
    S2 = S.copy()
    k = 250
    S2[k + 1:] = np.random.default_rng(9).normal(0, 5, S2[k + 1:].shape)   # poisoned future
    preds = []
    for stream in (S, S2):
        cfg = load_config()
        fm = ForwardModel(cfg, np.random.default_rng(1))
        fm.observe(stream[0], 0, learn=True)
        made = []
        for t, a in enumerate(Acts[:k]):
            fm.cache(a, t)
            made.append(fm.action.queue[10][-1][2].copy())   # the horizon-10 prediction made now
            fm.observe(stream[t + 1], t + 1, learn=True)
        preds.append(np.array(made))
    np.testing.assert_array_equal(preds[0], preds[1])


def test_reservoir_spectral_radius_below_one():
    cfg = load_config(overrides={"temporal_memory": "reservoir"})
    fm = ForwardModel(cfg, np.random.default_rng(4))
    assert 0 < fm.reservoir_radius < 1
    assert fm.action.f.W is fm.twin.f.W                      # the twin differs only in inputs
    assert fm.twin.f.W_in.shape[1] == 64 and fm.action.f.W_in.shape[1] == 72


def test_motor_evidence_favours_self_generated_change():
    S, Acts = linear_system()
    cfg = load_config()
    fm = ForwardModel(cfg, np.random.default_rng(1))
    fm.observe(S[0], 0, learn=True)
    ev_move, ev_still = [], []
    for t, a in enumerate(Acts):
        fm.cache(a, t)
        out = fm.observe(S[t + 1], t + 1, learn=True)
        if t > 3000 and "motor_evidence" in out:
            (ev_move if np.any(a) else ev_still).append(out["motor_evidence"])
    assert np.mean(ev_move) > np.mean(ev_still) + 1.0
