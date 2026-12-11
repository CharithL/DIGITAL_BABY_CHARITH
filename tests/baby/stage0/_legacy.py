"""Configs for tests of revision-1 mechanisms: the defaults with revision 2 switched off.

Revision 2 (change log 33-40) changed the defaults; the S1-S5 tests check mechanisms that still
exist under ``schedule: v1`` and ``exposure: legacy``, so they pin those flags here.
"""
from charith.baby.stage0.config import LEGACY_FLAGS
from charith.baby.stage0.config import load_config as _load_config


def load_config(path=None, condition=None, overrides=None, conditions_path=None):
    return _load_config(path, condition=condition, overrides={**LEGACY_FLAGS, **(overrides or {})},
                        conditions_path=conditions_path)
