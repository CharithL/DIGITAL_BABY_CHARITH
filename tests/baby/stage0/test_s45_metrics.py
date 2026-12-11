"""S4/S5 revision (review sections 3 and 4): per-modality gains at self-generated onsets,
balanced attribution metrics, thresholds that respect the definition of self, matched touch."""
import numpy as np

from _legacy import load_config   # revision-1 mechanisms: revision 2 pinned off
from charith.baby.stage0.evaluator.evaluator import ForwardModelStats
from charith.baby.stage0.evaluator.interventions import make_spec
from charith.baby.stage0.evaluator.metrics import (attribution_metrics, fit_attribution_thresholds_balanced,
                                                   session_events)
from charith.baby.stage0.seeds import SeedTree
from charith.baby.stage0.types import AgentOutputs, MotorCommand, Truth
from charith.baby.stage0.world.world import World


def _out(action, twin):
    ex = {"err_action": action, "err_twin": twin, "err_action_touch": action, "err_twin_touch": twin}
    for mod in ("touch", "proprio"):
        for d in (1, 3, 10):
            ex[f"err_action_{mod}_h{d}"] = action
            ex[f"err_twin_{mod}_h{d}"] = twin
    return AgentOutputs(extras=ex)


def _truth(moving):
    torque = np.full(8, 0.3) if moving else np.zeros(8)
    return Truth(np.zeros(48, np.int64), np.zeros(48, np.int64), extra={"torque": torque})


def test_self_generated_onsets_need_a_recent_motor_command():
    fm = ForwardModelStats(window=3)
    onset = {"n_onsets": 1, "n_ext": 0}
    quiet = {"n_onsets": 0, "n_ext": 0}
    # a twitch, then an onset two steps later: self-generated
    fm.update(_out(1.0, 2.0), _truth(True), quiet)
    fm.update(_out(1.0, 2.0), _truth(False), quiet)
    fm.update(_out(0.5, 1.0), _truth(False), onset)
    # a long still stretch, then an onset: drift (the wall moved, not the body)
    for _ in range(5):
        fm.update(_out(1.0, 1.0), _truth(False), quiet)
    fm.update(_out(1.0, 0.8), _truth(False), onset)
    s = fm.summary()
    assert s["n_self_contact_onsets"] == 2 and s["n_self_generated_onsets"] == 1 and s["n_drift_onsets"] == 1
    assert s["gain"]["self_onset_touch_h1"] == 0.5 and s["gain"]["self_onset_proprio_h10"] == 0.5
    assert s["gain"]["drift_onset_touch_h1"] < 0
    assert s["s4_touch_passes"] and s["s4_touch_gain_self_onsets_h1"] == 0.5


def _session(n_self=60, n_ext=12, seed=0):
    rng = np.random.default_rng(seed)
    T = 2000
    rec = {k: np.zeros(T, bool) for k in ("onset_self", "onset_ext", "moving", "cheek_self", "cheek_ext")}
    rec["label"] = np.array([""] * T, dtype=object)
    rec["E"] = rng.normal(0, 1, T)
    rec["p_self"] = np.full(T, 0.5)
    rec["orient"] = np.zeros(T)
    rec["state"] = np.array(["active_sleep"] * T, dtype=object)
    self_idx = rng.choice(np.arange(10, 1000, 4), n_self, replace=False)
    rec["onset_self"][self_idx] = True
    rec["moving"][self_idx] = True               # self-made: a motor command at the onset
    rec["E"][self_idx] += 3.0
    ext_idx = np.arange(1100, 1100 + 30 * n_ext, 30)
    for i in ext_idx:
        rec["label"][i:i + 4] = "external_touch"
        rec["onset_ext"][i] = True
    return rec


def test_attribution_metrics_balance_self_and_external_events():
    rec = _session()
    m = attribution_metrics(rec, rng=np.random.default_rng(1))
    assert m["n_events"]["self_contact"] == 60 and m["n_events"]["external_touch"] == 12
    assert m["n_balanced"] == 12 and m["ece_base_rate"] == 0.5
    n = m["n_events"]
    n_self = n["self_contact"] + n["own_movement"]
    assert abs(m["unbalanced_base_rate"] - n_self / (n_self + n["external_touch"] + n["passive_movement"])) < 1e-9
    assert set(m["auc_by_type"]) == {"passive_movement", "delayed_feedback", "omitted_contact", "external_touch", "mixed"}
    assert m["auc_by_type"]["external_touch"] > 0.8
    assert "delayed_feedback" in session_events(rec) and "omitted_contact" in session_events(rec)


def test_a_contact_without_a_recent_motor_command_is_drift_not_self():
    rec = _session(n_self=0, n_ext=0)
    rec["onset_self"][[100, 400]] = True
    rec["moving"][98] = True                     # a command two steps before the first onset only
    ev = session_events(rec)
    assert ev["self_contact"].tolist() == [100] and ev["drift_contact"].tolist() == [400]


def test_balanced_thresholds_never_call_self_when_the_twin_predicts_better():
    rng = np.random.default_rng(0)
    R = rng.normal(1.0, 0.2, 500)
    # motor evidence negative for every event: the twin always predicts better
    fit = fit_attribution_thresholds_balanced(rng.normal(-40, 5, 300), rng.normal(-60, 5, 80), R,
                                              rng.normal(1, 0.2, 300), rng.normal(1, 0.2, 80), rng)
    assert fit["youden_cut"] < 0 and fit["tau_E"] == 0.0 and fit["n_events_per_class"] == 80
    fit2 = fit_attribution_thresholds_balanced(rng.normal(30, 5, 300), rng.normal(10, 5, 80), R,
                                               rng.normal(1, 0.2, 300), rng.normal(1, 0.2, 80), rng)
    assert 10 < fit2["tau_E"] < 30


def test_external_touch_matched_to_self_touch():
    cfg = load_config(overrides={"environment": "open", "total_steps": 5000})
    world = World(cfg, SeedTree(1).subtree("world"))
    world.reset()
    match = {"pressure": 0.23, "patch": 3.0, "duration": 4.0}
    spec = make_spec("external_touch", np.random.default_rng(0), world, cfg.p("interventions"), match)
    assert spec["patch"] == 3 and spec["pressure"] == 0.23 and spec["duration"] == 4 and "radius" not in spec
    world.apply_intervention(spec)
    obs, truth = world.step(MotorCommand.zero())
    ext = truth.contact_source == 3
    assert ext.sum() >= 3 and abs(obs.touch[ext].max() - 0.23) < 1e-6
    default = make_spec("external_touch", np.random.default_rng(0), world, cfg.p("interventions"))
    assert "radius" in default and "patch" not in default
