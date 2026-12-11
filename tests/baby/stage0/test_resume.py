"""Checkpoint and resume (change log 57): a run interrupted mid-ladder and resumed from its last
weekly checkpoint writes exactly the files an uninterrupted run writes, and checkpointing itself
changes no output."""
import hashlib

import pytest

from charith.baby.stage0 import run as run_mod
from charith.baby.stage0.config import load_config
from charith.baby.stage0.run import CHECKPOINT, run_stage0

LADDER = {"exposure": "test", "total_steps": 400,
          "params": {"interventions": {"session_steps": 300}, "probes": {"body_map": {"shuffles": 5}}}}
CRASH_AT = 290          # a step after at least one weekly checkpoint, mid-segment


class Crash(Exception):
    pass


def _files(d):
    """Every output file and its digest, except wall-clock timings."""
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.iterdir()) if p.name != "timing.json"}


def _crash_at(monkeypatch, step):
    real = run_mod._step

    def step_or_crash(t, *a):
        if t == step:
            raise Crash
        real(t, *a)
    monkeypatch.setattr(run_mod, "_step", step_or_crash)


def test_resumed_run_matches_uninterrupted_run(tmp_path, monkeypatch):
    cfg = load_config(overrides=LADDER)
    run_stage0(cfg, seed=7, out_dir=tmp_path / "whole")
    assert not (tmp_path / "whole" / CHECKPOINT).exists()        # removed once the run finishes

    _crash_at(monkeypatch, CRASH_AT)
    with pytest.raises(Crash):
        run_stage0(cfg, seed=7, out_dir=tmp_path / "cut")
    assert (tmp_path / "cut" / CHECKPOINT).exists()
    assert not (tmp_path / "cut" / "metrics.json").exists()
    monkeypatch.undo()

    run_stage0(cfg, seed=7, out_dir=tmp_path / "cut", resume=True)
    assert _files(tmp_path / "cut") == _files(tmp_path / "whole")


def test_checkpointing_changes_no_output(tmp_path):
    cfg = load_config(overrides=LADDER)
    run_stage0(cfg, seed=3, out_dir=tmp_path / "on")
    run_stage0(cfg, seed=3, out_dir=tmp_path / "off", checkpoint=False)
    assert _files(tmp_path / "on") == _files(tmp_path / "off")


def test_resume_without_checkpoint_starts_afresh(tmp_path):
    cfg = load_config(overrides=LADDER)
    run_stage0(cfg, seed=3, out_dir=tmp_path / "a")
    run_stage0(cfg, seed=3, out_dir=tmp_path / "b", resume=True)
    assert _files(tmp_path / "a") == _files(tmp_path / "b")


def test_checkpoint_of_another_seed_is_refused(tmp_path, monkeypatch):
    cfg = load_config(overrides=LADDER)
    _crash_at(monkeypatch, CRASH_AT)
    with pytest.raises(Crash):
        run_stage0(cfg, seed=7, out_dir=tmp_path / "cut")
    monkeypatch.undo()
    with pytest.raises(ValueError):
        run_stage0(cfg, seed=8, out_dir=tmp_path / "cut", resume=True)
