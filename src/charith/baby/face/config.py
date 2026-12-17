"""Checked face settings and the nursery overrides for one session."""
from __future__ import annotations

import math
from pathlib import Path

import yaml

from ..nursery.config import ConfigError, REPO_ROOT, _merge, load_config

DEFAULT = REPO_ROOT / "configs" / "face" / "default.yaml"
CAREGIVERS = ("human", "scripted", "ollama")


def face_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))
    if path:
        custom = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if custom is not None:
            if not isinstance(custom, dict):
                raise ConfigError("face config must be a mapping")
            cfg = _merge(cfg, custom)
    # Only an explicit command-line --host may expose the server.
    if cfg["host"] != "127.0.0.1":
        raise ConfigError("use --host to change the loopback address")
    cfg = _merge(cfg, overrides or {})
    if cfg["caregiver"] not in CAREGIVERS:
        raise ConfigError(f"caregiver must be one of {CAREGIVERS}")
    for key in ("learn", "babble_sound"):
        if not isinstance(cfg[key], bool):
            raise ConfigError(f"{key} must be true or false")
    for key in ("port", "max_turns", "code_seed"):
        if type(cfg[key]) is not int or cfg[key] < 0:
            raise ConfigError(f"{key} must be a non-negative integer")
    if cfg["port"] > 65535 or cfg["max_turns"] == 0:
        raise ConfigError("port must be at most 65535 and max_turns must be positive")
    tick = cfg["turn_seconds"]
    if type(tick) not in (int, float) or not math.isfinite(tick) or tick <= 0:
        raise ConfigError("turn_seconds must be finite and positive")
    for key in ("host", "mind_file", "nursery_config"):
        if key == "nursery_config" and cfg[key] is None:
            continue
        if not isinstance(cfg[key], str) or not cfg[key].strip():
            raise ConfigError(f"{key} must be a non-empty string")
    return cfg


def nursery_config(face: dict) -> dict:
    backend = face["caregiver"]
    return load_config(face["nursery_config"], overrides={
        "steps": face["max_turns"], "world": {"code_seed": face["code_seed"]},
        "caregiver": {"backend": "scripted" if backend == "human" else backend},
    })
