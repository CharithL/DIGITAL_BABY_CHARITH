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
    "schedule": ("v1", "realistic"),
    "exposure": ("legacy", "R0", "R1", "R2", "test"),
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
    # Revision 2 (change log 33-40). The dataclass defaults are the revision-1 behaviour, so a
    # saved revision-1 snapshot rebuilds unchanged; default.yaml switches revision 2 on.
    schedule: str = "v1"               # v1: S2 clock and motor, linear cramp, wave pre-phase | realistic: entry 35
    exposure: str = "legacy"           # legacy: one run, age = t / total_steps | R0, R1, R2: the ladder (entry 37)
    breathing_movements: bool = False  # world: fetal breathing moves the back's indentation (entry 35)
    maternal_day: bool = False         # 24-h maternal clock: evening activity, walking, left side at night
    receptor_adaptation: bool = False  # world: receptors adapt to sustained pressure (entry 36)
    receptor_slow_adaptation: bool = False  # world: the sustained part adapts to a slow baseline (entry 48)
    waves_only: bool = False           # the touch map and its normaliser get only the skin waves (entry 39)
    touch_timing_shuffle: bool = False  # each receptor reaches the agent with its own fixed delay (entry 39)
    head_wall: bool = False            # world: the back of the head lies on the womb wall, as the back does (entry 58)
    firm_face_touch: bool = False      # world: a hand on the face indents it to face_full_depth (entry 58)
    onset_learning: bool = False       # touch map learns only from touch onsets, on the onset channels (entry 58)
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
        if self.receptor_slow_adaptation and not self.receptor_adaptation:
            raise ConfigError("receptor_slow_adaptation acts on the sustained term of receptor_adaptation "
                              "(change log 48): switch both on, or neither")
        if self.touch_timing_shuffle and self.exposure == "legacy":
            raise ConfigError("touch_timing_shuffle needs the exposure ladder (its delay lines are "
                              "prefilled before the first segment, change log 43)")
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
        """Hash of the config. Revision-2 flags still at their revision-1 value are left out, so a
        revision-1 snapshot keeps the digest it was saved with."""
        d = self.to_dict()
        for name in NEW_FLAG_NAMES:
            if d[name] == getattr(Stage0Config, name):
                del d[name]
        blob = json.dumps(d, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]

    def replace(self, **overrides: Any) -> "Stage0Config":
        """New config with overrides applied (same unknown-key rules as YAML)."""
        return from_dict(overrides, base=self)


FLAG_NAMES: tuple[str, ...] = tuple(f.name for f in fields(Stage0Config) if f.name != "params")

# Flags whose default.yaml value (revision 2) differs from the dataclass default (revision 1).
REVISION_2_FLAGS: dict[str, Any] = {"schedule": "realistic", "exposure": "R0", "breathing_movements": True,
                                    "maternal_day": True, "receptor_adaptation": True,
                                    "receptor_slow_adaptation": True}
# The revision-1 values of those flags: a config with these overrides behaves as revision 1 did.
LEGACY_FLAGS: dict[str, Any] = {name: getattr(Stage0Config, name) for name in REVISION_2_FLAGS}
NEW_FLAG_NAMES: tuple[str, ...] = (*REVISION_2_FLAGS, "waves_only", "touch_timing_shuffle", "head_wall", "firm_face_touch", "onset_learning")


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
    seed_sets: Mapping[str, tuple[int, ...]] = field(default_factory=dict)   # every named seed list

    def condition(self, name: str) -> dict[str, Any]:
        if name not in self.conditions:
            raise ConfigError(f"unknown condition {name!r}")
        return thaw(self.conditions[name])

    def seeds(self, name: str) -> tuple[int, ...]:
        if name not in self.seed_sets:
            raise ConfigError(f"unknown seed set {name!r}")
        return self.seed_sets[name]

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
    seed_sets = {name: tuple(int(s) for s in values) for name, values in seeds.items()}
    calibration = seed_sets.get("calibration", ())
    heldout = seed_sets.get("heldout", ())
    for name, values in seed_sets.items():
        if name != "calibration" and set(values) & set(calibration):
            raise ConfigError(f"calibration and {name} seeds must not overlap")
    groups = {g: tuple(names) for g, names in (data.get("groups") or {}).items()}
    for g, names in groups.items():
        missing = [n for n in names if n not in conditions]
        if missing:
            raise ConfigError(f"group {g!r} names unknown conditions {missing}")
    return ConditionSet(_freeze(conditions), calibration, heldout, MappingProxyType(groups),
                        MappingProxyType(seed_sets))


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
