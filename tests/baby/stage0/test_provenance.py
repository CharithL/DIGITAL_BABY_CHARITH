"""Provenance (review section 5): one config snapshot per grid, commit and dirty flag on every run."""
import json
import sys
from pathlib import Path

import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import stage0_ablation as ablation  # noqa: E402
from charith.baby.stage0 import config as config_module  # noqa: E402
from charith.baby.stage0.provenance import git_state, numerical_stack  # noqa: E402


def _runs():
    conds = config_module.load_conditions()
    return ablation.resolve_runs(["FULL", "env_bed"], [("", {})], ablation.parse_seeds("1", conds),
                                 dict(config_module.LEGACY_FLAGS), 30, None)


def test_a_rung_fixes_the_step_count():
    conds = config_module.load_conditions()
    seeds = ablation.parse_seeds("1", conds)
    with pytest.raises(SystemExit):
        ablation.resolve_runs(["FULL"], [("", {})], seeds, {"exposure": "R1"}, 30, None)
    runs = ablation.resolve_runs(["FULL"], [("", {})], seeds, ablation.rung_overrides("R1"), None, None)
    assert runs[0]["config"]["total_steps"] == 5_760_000 and runs[0]["config"]["exposure"] == "R1"


def test_workers_build_their_config_from_the_snapshot_only(monkeypatch):
    runs = _runs()

    def no_default(*args, **kwargs):
        raise AssertionError("default.yaml must not be read after launch")

    monkeypatch.setattr(config_module, "load_default", no_default)
    for entry in runs:
        cfg = ablation.config_from_snapshot(entry)
        assert cfg.digest() == entry["digest"] and cfg.total_steps == 30
    tampered = json.loads(json.dumps(runs[0]))
    tampered["config"]["params"]["body_map"]["eta0"] = 123.0
    with pytest.raises(RuntimeError):
        ablation.config_from_snapshot(tampered)


def test_provenance_fields():
    state = git_state()
    assert set(state) == {"git_commit", "git_dirty"}
    stack = numerical_stack()
    assert {"python", "numpy", "scipy", "executable", "project_venv", "user_site", "locations"} <= set(stack)
    assert set(stack["locations"]) == {"numpy", "scipy", "yaml"}


def test_dirty_tree_is_refused_unless_allowed(tmp_path, monkeypatch):
    dirty = {"git_commit": "0" * 40, "git_dirty": True, "stack": numerical_stack()}
    monkeypatch.setattr(ablation, "provenance", lambda: dirty)
    monkeypatch.setattr(ablation, "dirty_patch", lambda: "diff --git a/x b/x\n")
    small = '{"params": {"interventions": {"session_steps": 100}, "probes": {"body_map": {"shuffles": 5}}}}'
    argv = ["--conditions", "FULL", "--seeds", "1", "--rung", "test", "--set", small, "--jobs", "1",
            "--out", str(tmp_path / "g")]
    with pytest.raises(SystemExit):
        ablation.main(argv)
    assert not (tmp_path / "g" / "grid.json").exists()
    rows = ablation.main(argv + ["--allow-dirty"])
    out = tmp_path / "g"
    assert (out / "dirty.patch").read_text(encoding="utf-8").startswith("diff --git")
    grid = json.loads((out / "grid.json").read_text(encoding="utf-8"))
    assert grid["provenance"]["git_dirty"] is True and len(grid["runs"]) == 1
    row = rows[0]
    assert row["git_dirty"] is True and row["git_commit"] == "0" * 40
    assert row["config_digest"] == grid["runs"][0]["digest"]
    meta = yaml.safe_load((Path(row["run_dir"]) / "config.yaml").read_text(encoding="utf-8"))["meta"]
    assert meta["git_commit"] == "0" * 40 and meta["config_digest"] == row["config_digest"]
    assert meta["stack"]["executable"] and row["stack"]["numpy"] == meta["stack"]["numpy"]   # interpreter per run
    with pytest.raises(SystemExit):          # one grid per folder
        ablation.main(argv + ["--allow-dirty"])
