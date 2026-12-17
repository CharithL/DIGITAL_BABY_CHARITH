"""Every nursery flag earns its place: switching it off changes what it should, in a live run."""
from charith.baby.nursery.config import load_config
from charith.baby.nursery.session import run_session

SEEDS = (1, 2, 3)
STEPS = 300


def run(flags=None, **over):
    cfg = load_config(overrides={"steps": STEPS, **({"flags": flags} if flags else {}), **over})
    runs = [run_session(cfg, s) for s in SEEDS]
    return {k: sum(r[k] for r in runs) / len(runs) for k in runs[0]
            if isinstance(runs[0][k], (int, float)) and not isinstance(runs[0][k], bool)}, runs


def face_share(runs):
    return sum(r["infant_gaze_share"].get("face", 0) for r in runs) / len(runs)


BASE, BASE_RUNS = run()


def test_caregiver_off_means_silence_and_no_joint_attention():
    m, _ = run({"caregiver": False})
    assert m["caregiver_utterances"] == 0 and m["joint_attention_rate"] == 0
    assert BASE["caregiver_utterances"] > 0.5 * STEPS


def test_seeing_gaze_drives_joint_attention_and_contingency():
    m, _ = run({"caregiver_sees_gaze": False})
    assert m["joint_attention_rate"] < BASE["joint_attention_rate"] - 0.25
    assert m["gate_candidates"] < 0.6 * BASE["gate_candidates"]


def test_support_fading_reduces_joint_attention():
    m, _ = run(caregiver={"support": 0.2})
    assert m["joint_attention_rate"] < BASE["joint_attention_rate"] - 0.2


def test_caregiver_actions_flag():
    m, runs = run({"caregiver_actions": False})
    assert not any(r["effect_atoms"].get(a) for r in runs for a in ("POINT", "APPEAR", "DISAPPEAR"))
    assert any(r["effect_atoms"].get("POINT") for r in BASE_RUNS)


def test_infant_actions_and_babble_flags():
    m, runs = run({"infant_actions": False})
    assert m["infant_actions"] == 0 and BASE["infant_actions"] > 0
    assert not any(r["effect_atoms"].get("SHAKE") for r in runs)
    m, _ = run({"babble": False})
    assert m["infant_vocalisations"] == 0 and BASE["infant_vocalisations"] > 0


def test_speech_bias_draws_gaze_to_face():
    _, runs = run({"attention_speech": False})
    assert face_share(runs) < 0.5 * face_share(BASE_RUNS)


def test_cue_bias_raises_attention_dominance():
    m, _ = run({"attention_cue": False})
    assert m["mean_dominance"] < BASE["mean_dominance"]


def test_motion_bias_draws_gaze_to_things_that_moved():
    m, _ = run({"attention_motion": False})
    assert m["gaze_on_moved_rate"] < BASE["gaze_on_moved_rate"] - 0.05


def test_novelty_bias_moves_gaze_on():
    m, _ = run({"attention_novelty": False})
    assert m["gaze_switch_rate"] < BASE["gaze_switch_rate"]


def test_word_boundaries_flag(tmp_path):
    from charith.baby.nursery.report import load_steps
    cfg = load_config(overrides={"steps": 30, "flags": {"hear_word_boundaries": True}})
    run_session(cfg, 1, tmp_path)
    assert any(" " in r["infant"]["heard"] for r in load_steps(tmp_path))



def _utterances(flag, tmp_path, steps=300):
    import json
    cfg = load_config(overrides={"steps": steps, "flags": {"caregiver_bare_words": flag}})
    out = []
    for s in SEEDS:
        d = tmp_path / f"{flag}_{s}"
        summ = run_session(cfg, s, out_dir=d)
        out += [json.loads(l)["caregiver"]["utterance"] for l in open(d / "steps.jsonl")]
    return [u for u in out if u], summ


def test_bare_words_flag_gives_single_word_utterances(tmp_path):
    off, _ = _utterances(False, tmp_path)
    on, _ = _utterances(True, tmp_path)
    one = lambda us: sum(len(u.split()) == 1 for u in us) / len(us)  # noqa: E731
    colours = {"red", "blue", "yellow", "green", "brown"}
    bare_colours = lambda us: sum(u.strip("!.").lower() in colours for u in us)  # noqa: E731
    assert one(on) > one(off) + 0.08
    assert bare_colours(off) == 0 and bare_colours(on) > 10
