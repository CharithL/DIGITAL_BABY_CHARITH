"""Stage B: the attention gate, word grounding, and an ablation for every gate flag."""
import pytest

from charith.baby.language.stageb import run_stageB, stageB_config
from charith.baby.nursery.config import load_config as nursery_config
from charith.baby.nursery.session import run_session

LOW_SUPPORT = {"caregiver": {"support": 0.3}}   # the caregiver often labels its own focus


def run(**flags):
    return run_stageB(4, 300, nursery_over=LOW_SUPPORT, b_over={"flags": flags} if flags else None)


@pytest.fixture(scope="module")
def full():
    return run()


def test_grounds_object_words_through_the_gate(full):
    pu = full["purity"]["shape"]
    assert pu["words_known"] >= 3 and pu["mean_p_true"] > 0.95
    means = {g["word"]: g["means"] for g in full["grounded_shape"]}
    assert means.get("ball") == "sphere" and means.get("duck") == "duck"


def test_gate_matters(full):
    off = run(gate=False)
    assert off["bindings"] > 2 * full["bindings"]
    assert off["purity"]["shape"]["mean_p_true"] < full["purity"]["shape"]["mean_p_true"] - 0.2


def test_joint_attention_is_the_key_condition(full):
    assert run(gate_joint=False)["purity"]["shape"]["mean_p_true"] < full["purity"]["shape"]["mean_p_true"] - 0.2


def test_dominance_and_contingency_flags_change_what_is_bound(full):
    # Dominance and contingency barely change purity here (documented in docs/stageB.md);
    # this pins that the flags are live.
    assert run(gate_dominance=False)["bindings"] > full["bindings"]
    assert run(gate_contingent=False)["bindings"] > full["bindings"]


def test_word_learning_off_learns_nothing():
    r = run(word_learning=False)
    assert r["bindings"] == 0 and r["purity"]["shape"]["words_known"] == 0


def test_gate_never_reads_truth():
    import inspect
    from charith.baby.language import words
    src = inspect.getsource(words)
    for forbidden in ("attending_to", "slot_to_oid", "caregiver_view", ".name"):
        assert forbidden not in src


def test_caregiver_gaze_is_visible_only_with_flag():
    seen = {True: [], False: []}
    for flag in (True, False):
        class Spy:
            def observe(self, t, percept, heard, own):
                seen[flag].append(any(d["caregiver_looks"] for d in percept))
        cfg = nursery_config(overrides={"steps": 40, "flags": {"infant_sees_caregiver_gaze": flag}})
        run_session(cfg, 1, learners=[Spy()])
    assert any(seen[True]) and not any(seen[False])


def test_code_seed_keeps_perception_stable():
    import numpy as np
    from charith.baby.nursery.world import Nursery
    cfg = nursery_config(overrides={"world": {"code_seed": 7}})
    a, b = Nursery(cfg, np.random.default_rng(1)), Nursery(cfg, np.random.default_rng(2))
    assert a._shape_code == b._shape_code and a._slot == b._slot


def test_config_rejects_unknown_key():
    from charith.baby.nursery.config import ConfigError
    with pytest.raises(ConfigError):
        stageB_config({"flags": {"telepathy": True}})
