import pickle

import pytest

from charith.baby.face.config import face_config, nursery_config
from charith.baby.face.mind import load_mind, new_mind, save_mind
from charith.baby.face.server import FaceSession
from charith.baby.nursery.session import run_session


def test_save_and_reload(tmp_path):
    path = tmp_path / "new" / "mind.pkl"
    cfg = nursery_config(face_config(overrides={"max_turns": 50}))
    mind = new_mind()
    run_session(cfg, 1, learners=[mind])
    save_mind(path, mind, 7, "test-commit")
    assert not path.with_suffix(".pkl.tmp").exists()
    assert pickle.loads(path.read_bytes())["git_commit"] == "test-commit"
    loaded = load_mind(path, 7)
    assert loaded.words.n_events == mind.words.n_events > 0
    assert loaded.seq is loaded.words.seg
    for kind in ("shape", "colour"):
        assert loaded.words.grounded(kind) == mind.words.grounded(kind)
    with pytest.raises(ValueError, match="code_seed"):
        load_mind(path, 8)


def test_gate_flash_tracks_real_increases_and_previous_gaze():
    face = face_config(overrides={"max_turns": 50, "turn_seconds": 0.001, "caregiver": "scripted"})
    cfg = nursery_config(face)
    mind = new_mind()
    run_session(cfg, 1, learners=[mind])
    session = FaceSession(cfg, face, mind)
    count = mind.words.n_events
    previous = None
    flashes = []

    def observe(rec):
        nonlocal count, previous
        session.on_step(rec)
        assert "mind" not in rec
        view = session.latest["mind"]
        assert view["new_binding"] == (mind.words.n_events > count)
        if view["new_binding"]:
            assert view["binding_target"] == previous
            assert view["segmented"] == mind.words.words_in(rec["infant"]["heard"])[:12]
            flashes.append(rec["t"])
        previous = rec["infant"]["gaze"]
        count = mind.words.n_events

    run_session(cfg, 2, learners=[mind], on_step=observe)
    assert flashes and 1 not in flashes


@pytest.mark.parametrize("override", [{"typo": 1}, {"learn": "true"}, {"turn_seconds": 0},
                                      {"caregiver": "unknown"}, {"host": "0.0.0.0"}])
def test_invalid_settings(tmp_path, override):
    import yaml
    path = tmp_path / "face.yaml"
    path.write_text(yaml.safe_dump(override))
    with pytest.raises(ValueError):
        face_config(path)
