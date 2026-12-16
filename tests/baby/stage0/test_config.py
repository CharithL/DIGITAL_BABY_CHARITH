"""Config: YAML round trip, conditions, unknown keys are errors."""
from dataclasses import FrozenInstanceError

import pytest
import yaml

from charith.baby.stage0.config import (DEFAULT_YAML, FLAG_NAMES, LEGACY_FLAGS, NEW_FLAG_NAMES,
                                        REVISION_2_FLAGS, ConfigError, Stage0Config, from_dict,
                                        load_conditions, load_config, load_default, load_yaml_dict)

APPENDIX_A_FLAGS = {
    "environment", "self_contact", "twitches", "weak_early_muscle", "pairing_shuffle",
    "homeostasis", "three_factor", "surprise_modulation", "efference_copy", "efference_shuffle",
    "temporal_memory", "lateral_dynamics", "inhibition_maturation", "gain_schedule",
    "plasticity_schedule", "waves", "wave_structure", "visual_plasticity", "prenatal_filter",
    "heartbeat", "caregiver_exposure", "replay", "consolidation",
    "body_map", "forward_model", "attribution", "audition",
}


def test_yaml_round_trip(tmp_path):
    cfg = load_default()
    path = tmp_path / "cfg.yaml"
    path.write_text(cfg.to_yaml(), encoding="utf-8")
    again = load_config(path)
    assert again == cfg
    assert again.digest() == cfg.digest()
    changed = cfg.replace(environment="bed", params={"log": {"chunk_steps": 250}})
    path.write_text(changed.to_yaml(), encoding="utf-8")
    assert load_config(path) == changed
    assert changed.p("log.chunk_steps") == 250 and changed.digest() != cfg.digest()


def test_default_yaml_flags_match_dataclass():
    """default.yaml equals the dataclass defaults except the declared revision-2 switches."""
    data = load_yaml_dict(DEFAULT_YAML)
    for name in FLAG_NAMES:
        if name in REVISION_2_FLAGS:
            assert data[name] == REVISION_2_FLAGS[name] != getattr(Stage0Config, name), name
        else:
            assert data[name] == getattr(Stage0Config, name), name


def test_revision_1_snapshots_keep_their_digest():
    """A revision-1 config (no revision-2 keys) hashes as it did before revision 2 existed."""
    cfg = load_config(overrides=LEGACY_FLAGS)
    d = cfg.to_dict()
    old = {k: v for k, v in d.items() if k not in NEW_FLAG_NAMES}
    assert Stage0Config(**old).digest() == cfg.digest()
    assert load_config().digest() != cfg.digest()


def test_every_appendix_a_flag_is_a_field():
    assert APPENDIX_A_FLAGS <= set(FLAG_NAMES)


def test_conditions_parse():
    conds = load_conditions()
    assert "FULL" in conds.conditions
    assert len(conds.heldout_seeds) >= 5 and conds.calibration_seeds
    assert not set(conds.heldout_seeds) & set(conds.calibration_seeds)
    for name in conds.conditions:
        load_config(condition=name)
    for group in conds.groups:
        assert conds.group(group)


def test_unknown_keys_raise(tmp_path):
    with pytest.raises(ConfigError):
        from_dict({"no_such_flag": True})
    with pytest.raises(ConfigError):
        from_dict({"params": {"log": {"no_such_param": 1}}})
    with pytest.raises(ConfigError):
        load_config(condition="NO_SUCH_CONDITION")
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"twitches": False, "twiches": True}), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)
    with pytest.raises(TypeError):
        Stage0Config(no_such_flag=True)


def test_bad_values_raise():
    with pytest.raises(ConfigError):
        Stage0Config(environment="moon")
    with pytest.raises(ConfigError):
        Stage0Config(twitches="yes")
    with pytest.raises(ConfigError):
        Stage0Config(total_steps=0)


def test_config_is_frozen():
    cfg = load_default()
    with pytest.raises(FrozenInstanceError):
        cfg.environment = "bed"
    with pytest.raises(TypeError):
        cfg.params["log"]["chunk_steps"] = 3
    assert hash(cfg) == hash(load_default())
