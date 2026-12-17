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


def test_bare_words_with_whole_known_words_ground_colour_words():
    # Mixed-colour nursery: colour words are only learned whole when the caregiver sometimes says
    # them alone AND Stage A keeps a known word whole. Either one alone gives none.
    kw = dict(sessions=4, steps=150, first_seed=51, nursery_file="configs/nursery/mixed_colours.yaml")
    bare = {**LOW_SUPPORT, "flags": {"caregiver_bare_words": True}}
    no_bare = {**LOW_SUPPORT, "flags": {"caregiver_bare_words": False}}
    whole, split = {"flags": {"known_words_whole": True}}, {"flags": {"known_words_whole": False}}
    both = run_stageB(**kw, nursery_over=bare, a_over=whole)["purity"]["colour"]
    assert both["words_known"] >= 2 and both["mean_p_true"] > 0.8
    assert run_stageB(**kw, nursery_over=bare, a_over=split)["purity"]["colour"]["words_known"] == 0
    assert run_stageB(**kw, nursery_over=no_bare, a_over=whole)["purity"]["colour"]["words_known"] == 0


def test_stageB_run_saves_a_checkpoint_and_carries_lineage(tmp_path):
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
    import stageB_run
    from charith.baby.language.checkpoint import load_mind
    r1 = stageB_run.main(["--sessions", "2", "--steps", "40", "--out", str(tmp_path / "a"), "--replay-control"])
    p1 = tmp_path / "a" / "live" / "mind.pkl"
    m1, meta1 = load_mind(p1, code_seed=7)
    assert [s["seed"] for s in meta1["sessions"]] == [1, 2]
    assert meta1["stats"]["bindings"] == r1["full"]["bindings"]
    assert (tmp_path / "a" / "replay" / "mind.pkl").exists()
    json.loads((tmp_path / "a" / "stageB_results.json").read_text())   # objects were dropped
    stageB_run.main(["--sessions", "1", "--steps", "40", "--first-seed", "3", "--from-mind", str(p1),
                     "--out", str(tmp_path / "b")])
    m2, meta2 = load_mind(tmp_path / "b" / "live" / "mind.pkl", code_seed=7)
    assert [s["seed"] for s in meta2["sessions"]] == [1, 2, 3] and meta2["parent"] == str(p1)
    assert m2.seq.utterances_heard > m1.seq.utterances_heard
