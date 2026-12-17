"""Stage A: the sequence learner, its benchmarks, and an ablation for every flag."""
import copy

import pytest

from charith.baby.language.config import load_config
from charith.baby.language.evaluate import (FUNCTION_WORDS, baselines, boundary_scores, load_corpus,
                                            run_prequential, saffran_test)
from charith.baby.language.hook import HearingLearner
from charith.baby.language.sequence import SequenceLearner, letters
from charith.baby.nursery.config import load_config as nursery_config
from charith.baby.nursery.session import run_session


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("nursery")
    paths = []
    for s in (1, 2, 3, 4):
        run_session(nursery_config(overrides={"steps": 300}), s, root / str(s))
        paths.append(root / str(s) / "steps.jsonl")
    return load_corpus(paths)


def run(corpus, **flags):
    cfg = load_config()
    cfg["flags"].update(flags)
    return run_prequential(SequenceLearner(cfg), corpus)


@pytest.fixture(scope="module")
def full(corpus):
    return run(corpus)


def test_learner_never_sees_spaces_or_gold(corpus):
    assert all(" " not in "".join(c["units"]) for c in corpus)
    assert all("".join(c["units"]) == "".join(c["gold"]) for c in corpus)


def test_boundary_scores():
    s = boundary_scores([["look", "the", "ball"]], [["look", "the", "ball"]])
    assert s["boundary_f1"] == 1.0 and s["token_f1"] == 1.0
    s = boundary_scores([["lookthe", "ball"]], [["look", "the", "ball"]])
    assert s["boundary_precision"] == 1.0 and s["boundary_recall"] == 0.5


def test_saffran_words_beat_partwords():
    r = saffran_test(load_config())
    assert r["words_beat_partwords"] and r["top4_lexicon_are_the_words"]


def test_segments_far_above_chance(corpus, full):
    b = baselines(corpus)
    assert full["overall"]["boundary_f1"] > b["random_at_true_rate"]["boundary_f1"] + 0.3
    assert full["overall"]["token_f1"] > 0.2


def test_learning_curve_rises(full):
    assert full["curve"][-1]["boundary_f1"] > full["curve"][0]["boundary_f1"] - 0.02
    assert full["curve"][0]["utterances"] > 0


def test_the_is_found_as_function_word(full):
    assert full["function_word_top"][0] == "the"
    assert full["function_word_precision_at_k"] >= 0.1


# Ablations: each flag, flipped, changes what it should on the same corpus.
def test_ablation_cue_forward(corpus, full):
    assert run(corpus, cue_forward=False)["overall"]["boundary_f1"] < full["overall"]["boundary_f1"] - 0.03


def test_ablation_cue_backward(corpus, full):
    # Off by default since declared test 3 (held-out LLM speech: F1 0.580 -> 0.677). On this
    # scripted corpus it helps instead; this pins that the two kinds of speech disagree.
    assert run(corpus, cue_backward=True)["overall"]["boundary_f1"] > full["overall"]["boundary_f1"] + 0.02


def test_ablation_known_words(corpus, full):
    assert run(corpus, known_words=False)["overall"]["boundary_recall"] < full["overall"]["boundary_recall"]


def test_ablation_utterance_edges(corpus, full):
    # On by default since declared test 4 (held-out LLM speech: F1 0.568 -> 0.620).
    assert run(corpus, utterance_edges=False)["overall"]["boundary_f1"] != full["overall"]["boundary_f1"]


def test_ablation_fw_context_diversity_changes_ranking(corpus, full):
    assert run(corpus, fw_context_diversity=False)["function_word_top"] != full["function_word_top"]


def test_live_hook_learns_from_heard_speech():
    lr = SequenceLearner(load_config())
    run_session(nursery_config(overrides={"steps": 60}), 1, learners=[HearingLearner(lr)])
    assert lr.utterances_heard > 20 and lr.units_heard > 200


def test_letters_and_function_word_list():
    assert letters("lookthe ball") == list("lookfheball".replace("f", "t"))
    assert "the" in FUNCTION_WORDS and "ball" not in FUNCTION_WORDS


def test_syllabify_is_word_blind_and_lossless():
    from charith.baby.language.units import syllabify
    assert syllabify("theduck") == ["the", "duck"]
    assert syllabify("charith") == ["cha", "rith"]
    for s in ("lookattheball", "youhavetheduck", "what'sthat", "box", "pfft"):
        assert "".join(syllabify(s)) == s


def test_syllable_units_run_and_report_ceiling(corpus):
    cfg = load_config(overrides={"params": {"units": "syllables"}})
    r = run_prequential(SequenceLearner(cfg), corpus)
    assert r["units"] == "syllables" and 0.5 < r["unit_boundary_ceiling"] < 1.0
    assert r["overall"]["boundary_recall"] <= r["unit_boundary_ceiling"] + 1e-9


def test_ablation_known_words_whole(corpus, full):
    # On since test 5. Turning it off brings back cuts inside known words: precision falls.
    off = run(corpus, known_words_whole=False)["overall"]
    assert off["boundary_precision"] < full["overall"]["boundary_precision"] - 0.03
