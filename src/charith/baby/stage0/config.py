"""Stage 0 configuration.

One frozen ``Stage0Config`` holds every module flag (guide Appendix A) plus a ``params``
tree of numeric parameters. ``configs/stage0/default.yaml`` is the single source of the
parameter defaults. Overrides (a YAML file, a named condition, CLI values) may only change
keys that already exist: an unknown key is an error at every level.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
CONFIG_DIR = Path(os.environ.get("CHARITH_STAGE0_CONFIG_DIR", REPO_ROOT / "configs" / "stage0"))
DEFAULT_YAML = CONFIG_DIR / "default.yaml"
CONDITIONS_YAML = CONFIG_DIR / "conditions.yaml"

CHOICES: dict[str, tuple[str, ...]] = {
    "environment": ("womb", "womb_rigid", "bed", "open"),
    "contact_model": ("continuous", "collision"),
    "body_map_input": ("split", "joint"),
    "temporal_memory": ("delays", "reservoir"),
    "wave_structure": ("real", "noise", "spatial_shuffle", "temporal_shuffle"),
    "prenatal_filter": ("waveform", "envelope", "none"),
    "speech_source": ("synthetic", "tts"),
}


class ConfigError(ValueError):
    pass


def _freeze(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return MappingProxyType({str(k): _freeze(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze(v) for v in obj)
    return obj


def thaw(obj: Any) -> Any:
    """Plain (YAML-serialisable) copy of a frozen parameter tree."""
    if isinstance(obj, Mapping):
        return {k: thaw(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [thaw(v) for v in obj]
    return obj


@dataclass(frozen=True)
class Stage0Config:
    total_steps: int = 50_000
    dt_ms: int = 20
    environment: str = "womb"          # womb | womb_rigid | bed | open
    contact_model: str = "continuous"  # continuous | collision (the S1 world, kept as a condition)
    self_contact: bool = True
    twitches: bool = True              # False = matched-budget continuous movement
    weak_early_muscle: bool = True
    body_map: bool = True
    body_map_input: str = "split"      # split: touch map (3b) + position map (3a) | joint: one map on both
    touch_protomap: bool = True        # spontaneous skin waves before movement shape a coarse touch map
    homeostasis: bool = True
    three_factor: bool = True
    surprise_modulation: bool = False  # switched on only after S5 passes
    forward_model: bool = True
    efference_copy: bool = True
    efference_shuffle: bool = False
    temporal_memory: str = "delays"    # delays | reservoir
    attribution: bool = True
    lateral_dynamics: bool = False     # S6 parked until S3.5 passes (guide default: True)
    inhibition_maturation: bool = True
    gain_schedule: bool = True
    plasticity_schedule: bool = True
    waves: bool = False                # S7 parked, not wired into Stage0Agent (guide default: True)
    wave_structure: str = "real"       # real | noise | spatial_shuffle | temporal_shuffle
    wave_direction_bias: bool = False
    visual_plasticity: bool = False    # S7 parked (guide default: True)
    audition: bool = True
    prenatal_filter: str = "waveform"  # waveform | envelope | none
    heartbeat: bool = True
    caregiver_exposure: bool = True
    speech_source: str = "synthetic"   # synthetic | tts
    pairing_shuffle: bool = False
    replay: bool = False
    consolidation: bool = True
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for f in fields(self):
            if f.name == "params":
                continue
            value, default = getattr(self, f.name), f.default
            if isinstance(default, bool):
                if not isinstance(value, bool):
                    raise ConfigError(f"{f.name} must be a bool, got {value!r}")
            elif isinstance(default, int):
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise ConfigError(f"{f.name} must be a positive int, got {value!r}")
            elif value not in CHOICES[f.name]:
                raise ConfigError(f"{f.name} must be one of {CHOICES[f.name]}, got {value!r}")
        if not isinstance(self.params, Mapping):
            raise ConfigError("params must be a mapping")
        object.__setattr__(self, "params", _freeze(self.params))

    def __hash__(self) -> int:
        return hash(self.digest())

    def p(self, dotted: str) -> Any:
        """Look up a parameter by dotted path, e.g. ``cfg.p("body_map.eta0")``."""
        node: Any = self.params
        for part in dotted.split("."):
            if not isinstance(node, Mapping) or part not in node:
                raise ConfigError(f"missing parameter {dotted!r}")
            node = node[part]
        return node

    def to_dict(self) -> dict[str, Any]:
        out = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "params"}
        out["params"] = thaw(self.params)
        return out

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=True, default_flow_style=False)

    def digest(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]

    def replace(self, **overrides: Any) -> "Stage0Config":
        """New config with overrides applied (same unknown-key rules as YAML)."""
        return from_dict(overrides, base=self)


FLAG_NAMES: tuple[str, ...] = tuple(f.name for f in fields(Stage0Config) if f.name != "params")


def _deep_merge(base: dict[str, Any], over: Mapping[str, Any], path: str = "") -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in over.items():
        where = f"{path}.{key}" if path else str(key)
        if key not in out:
            raise ConfigError(f"unknown key {where!r}")
        base_is_map = isinstance(out[key], Mapping)
        if base_is_map != isinstance(value, Mapping):
            raise ConfigError(f"type mismatch at {where!r}")
        out[key] = _deep_merge(out[key], value, where) if base_is_map else copy.deepcopy(thaw(value))
    return out


def load_yaml_dict(path: str | os.PathLike) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping")
    return data


def load_default(path: str | os.PathLike | None = None) -> Stage0Config:
    path = Path(path or DEFAULT_YAML)
    data = load_yaml_dict(path)
    unknown = sorted(set(data) - set(FLAG_NAMES) - {"params"})
    if unknown:
        raise ConfigError(f"unknown keys in {path}: {unknown}")
    return Stage0Config(**data)


def from_dict(overrides: Mapping[str, Any], base: Stage0Config | None = None) -> Stage0Config:
    base = base if base is not None else load_default()
    return Stage0Config(**_deep_merge(base.to_dict(), overrides))


@dataclass(frozen=True)
class ConditionSet:
    conditions: Mapping[str, Mapping[str, Any]]
    calibration_seeds: tuple[int, ...]
    heldout_seeds: tuple[int, ...]
    groups: Mapping[str, tuple[str, ...]]

    def condition(self, name: str) -> dict[str, Any]:
        if name not in self.conditions:
            raise ConfigError(f"unknown condition {name!r}")
        return thaw(self.conditions[name])

    def group(self, name: str) -> tuple[str, ...]:
        if name not in self.groups:
            raise ConfigError(f"unknown condition group {name!r}")
        return self.groups[name]


def load_conditions(path: str | os.PathLike | None = None,
                    base: Stage0Config | None = None) -> ConditionSet:
    data = load_yaml_dict(path or CONDITIONS_YAML)
    unknown = sorted(set(data) - {"seeds", "conditions", "groups"})
    if unknown:
        raise ConfigError(f"unknown keys in conditions file: {unknown}")
    conditions = data.get("conditions") or {}
    base = base if base is not None else load_default()
    for name, over in conditions.items():
        if not isinstance(over, Mapping):
            raise ConfigError(f"condition {name!r} must be a mapping")
        from_dict(over, base=base)  # validates every key and value
    seeds = data.get("seeds") or {}
    calibration = tuple(int(s) for s in seeds.get("calibration", ()))
    heldout = tuple(int(s) for s in seeds.get("heldout", ()))
    if set(calibration) & set(heldout):
        raise ConfigError("calibration and held-out seeds must not overlap")
    groups = {g: tuple(names) for g, names in (data.get("groups") or {}).items()}
    for g, names in groups.items():
        missing = [n for n in names if n not in conditions]
        if missing:
            raise ConfigError(f"group {g!r} names unknown conditions {missing}")
    return ConditionSet(_freeze(conditions), calibration, heldout, MappingProxyType(groups))


def load_config(path: str | os.PathLike | None = None, condition: str | None = None,
                overrides: Mapping[str, Any] | None = None,
                conditions_path: str | os.PathLike | None = None) -> Stage0Config:
    """Defaults, then a YAML override file, then a named condition, then explicit overrides."""
    cfg = load_default()
    if path is not None and Path(path).resolve() != DEFAULT_YAML.resolve():
        cfg = from_dict(load_yaml_dict(path), base=cfg)
    if condition:
        cfg = from_dict(load_conditions(conditions_path, base=cfg).condition(condition), base=cfg)
    if overrides:
        cfg = from_dict(overrides, base=cfg)
    return cfg
