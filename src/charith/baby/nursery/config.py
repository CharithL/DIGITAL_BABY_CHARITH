"""Nursery configuration: ``configs/nursery/default.yaml`` plus checked overrides.

Overrides (a YAML file, ``--set`` JSON, CLI values) may only change keys that already exist, so a
typo is an error rather than a silently ignored setting. The ``world.objects`` list is replaced
as a whole when overridden.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_YAML = REPO_ROOT / "configs" / "nursery" / "default.yaml"
BACKENDS = ("scripted", "ollama", "replay")


class ConfigError(ValueError):
    pass


def _merge(base: dict, over: Mapping, path: str = "") -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        where = f"{path}.{k}" if path else str(k)
        if k not in out:
            raise ConfigError(f"unknown config key: {where}")
        if isinstance(out[k], dict) and isinstance(v, Mapping):
            out[k] = _merge(out[k], v, where)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None, overrides: Mapping | None = None) -> dict[str, Any]:
    with open(DEFAULT_YAML, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if path:
        with open(path, encoding="utf-8") as fh:
            cfg = _merge(cfg, yaml.safe_load(fh) or {})
    if overrides:
        cfg = _merge(cfg, overrides)
    validate(cfg)
    return cfg


def validate(cfg: Mapping) -> None:
    if cfg["caregiver"]["backend"] not in BACKENDS:
        raise ConfigError(f"caregiver.backend must be one of {BACKENDS}")
    if cfg["caregiver"]["backend"] == "replay" and not cfg["caregiver"]["replay_log"]:
        raise ConfigError("caregiver.backend=replay needs caregiver.replay_log")
    for k, v in cfg["flags"].items():
        if not isinstance(v, bool):
            raise ConfigError(f"flags.{k} must be true or false")
    if not 0.0 <= float(cfg["caregiver"]["support"]) <= 1.0:
        raise ConfigError("caregiver.support must be in [0, 1]")
    w, h = cfg["world"]["width"], cfg["world"]["height"]
    for o in cfg["world"]["objects"]:
        x, y = o["at"]
        if not (0 <= x < w and 0 <= y < h):
            raise ConfigError(f"object {o['name']} starts outside the nursery")


def digest(cfg: Mapping) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
