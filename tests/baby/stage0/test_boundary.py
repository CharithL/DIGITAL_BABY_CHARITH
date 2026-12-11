"""The learner never sees the answers: agent/ and learner/ never touch world, evaluator or truth."""
import ast
import re
from pathlib import Path

import numpy as np
import pytest

from charith.baby.stage0.config import load_config
from charith.baby.stage0.learner.agent import Stage0Agent
from charith.baby.stage0.seeds import SeedTree
from charith.baby.stage0.types import Truth
from charith.baby.stage0.world.world import World

PKG = Path(__file__).resolve().parents[3] / "src" / "charith" / "baby" / "stage0"
GUARDED = ("agent", "learner")
FORBIDDEN = {"world", "evaluator", "truth"}
TRUTH_WORD = re.compile(r"\bTruth\b")


def guarded_files():
    files = [p for sub in GUARDED for p in sorted((PKG / sub).rglob("*.py"))]
    assert files, "no guarded modules found"
    return files


def violations(path: Path) -> list[str]:
    source = path.read_text(encoding="utf-8")
    found = [f"mentions Truth (line {source[:m.start()].count(chr(10)) + 1})"
             for m in TRUTH_WORD.finditer(source)]
    for node in ast.walk(ast.parse(source, filename=str(path))):
        if isinstance(node, ast.Import):
            found += [f"import {a.name}" for a in node.names if set(a.name.split(".")) & FORBIDDEN]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if set(module.split(".")) & FORBIDDEN:
                found.append(f"from {'.' * node.level}{module} import ...")
            found += [f"from {'.' * node.level}{module} import {a.name}"
                      for a in node.names if a.name in FORBIDDEN]
    return found


@pytest.mark.parametrize("path", guarded_files(), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_guarded_module_respects_boundary(path):
    assert violations(path) == []


def test_checker_catches_violations(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("from ..world import body\nfrom .. import evaluator\nx: 'Truth' = None\n")
    assert len(violations(bad)) == 3


def test_observe_accepts_only_observation():
    cfg = load_config(overrides={"total_steps": 10})
    world = World(cfg, SeedTree(3).subtree("world"))
    obs, truth = world.reset()
    agent = Stage0Agent(cfg, SeedTree(3).subtree("agent"), wiring=world.wiring())
    agent.observe(obs)
    for bad in (truth, (obs, truth), {"touch": obs.touch}, obs.touch):
        with pytest.raises(TypeError):
            agent.observe(bad)
    assert isinstance(truth, Truth)


def test_observation_arrays_are_read_only():
    cfg = load_config(overrides={"total_steps": 10})
    obs, _ = World(cfg, SeedTree(3).subtree("world")).reset()
    with pytest.raises(ValueError):
        obs.touch[0] = 1.0
    assert obs.touch.dtype == np.float32
