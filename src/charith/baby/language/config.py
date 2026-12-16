"""Stage A configuration: ``configs/stageA/default.yaml`` plus checked overrides."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

from ..nursery.config import ConfigError, _merge, digest  # noqa: F401  (same rules as the nursery)

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_YAML = REPO_ROOT / "configs" / "stageA" / "default.yaml"


def load_config(path: str | Path | None = None, overrides: Mapping | None = None) -> dict[str, Any]:
    with open(DEFAULT_YAML, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if path:
        with open(path, encoding="utf-8") as fh:
            cfg = _merge(cfg, yaml.safe_load(fh) or {})
    if overrides:
        cfg = _merge(cfg, overrides)
    for k, v in cfg["flags"].items():
        if not isinstance(v, bool):
            raise ConfigError(f"flags.{k} must be true or false")
    return cfg
