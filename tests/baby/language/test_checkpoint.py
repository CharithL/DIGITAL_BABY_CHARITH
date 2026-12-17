import json

import numpy as np
import pytest

from charith.baby.language.checkpoint import (check_perception, load_mind, mind_stats, new_mind,
                                              perception_of, rebuild_mind_from_logs, save_mind)
from charith.baby.nursery.config import load_config
from charith.baby.nursery.session import run_session
from charith.baby.nursery.world import Nursery


def _raise(tmp_path, steps=120):
    cfg = load_config(overrides={"steps": steps, "world": {"code_seed": 7}})
    mind = new_mind()
    for s in (1, 2):
        run_session(cfg, s, tmp_path / f"session_seed{s}", learners=[mind])
    return cfg, mind


def test_save_load_roundtrip_and_never_overwrite(tmp_path):
    cfg, mind = _raise(tmp_path)
    p = tmp_path / "m.pkl"
    world = Nursery(cfg, np.random.default_rng(0))
    save_mind(p, mind, code_seed=7, git_commit="x", sessions=[{"seed": 1}], perception=perception_of(world))
    assert json.loads((tmp_path / "m.pkl.json").read_text())["stats"]["bindings"] == mind.words.n_events
    with pytest.raises(FileExistsError):
        save_mind(p, mind, code_seed=7, git_commit="x")
    m2, meta = load_mind(p, 7)
    assert mind_stats(m2) == mind_stats(mind)
    assert m2.words.grounded("shape") == mind.words.grounded("shape")
    assert meta["sessions"] == [{"seed": 1}]
    with pytest.raises(ValueError):
        load_mind(p, 8)
    check_perception(meta, world)
    bad = {"perception": {"shape_codes": {k: v + 1 for k, v in world._shape_code.items()},
                          "colour_codes": {}}}
    with pytest.raises(ValueError):
        check_perception(bad, world)


def test_rebuild_from_logs_reproduces_the_mind(tmp_path):
    _, mind = _raise(tmp_path)
    rebuilt, rep = rebuild_mind_from_logs([tmp_path / "session_seed1", tmp_path / "session_seed2"])
    assert rep["ok"] and all(r["matched"] for r in rep["sessions"])
    assert mind_stats(rebuilt) == mind_stats(mind)
    assert rebuilt.words.grounded("colour") == mind.words.grounded("colour")


def test_rebuild_detects_a_log_that_does_not_match(tmp_path):
    _raise(tmp_path, steps=60)
    steps = tmp_path / "session_seed1" / "steps.jsonl"
    rows = [json.loads(x) for x in steps.read_text().splitlines()]
    rows[10]["infant"]["vocalisation"] = "zzz"
    steps.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    _, rep = rebuild_mind_from_logs([tmp_path / "session_seed1"])
    assert not rep["ok"] and rep["sessions"][0]["first_mismatch_turn"] == 11
