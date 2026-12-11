"""One seed tree for all randomness.

Each named child is keyed by a stable hash of its name (not Python's salted ``hash``), so
adding a module never shifts the streams of the others.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np


def stable_key(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "little")


class SeedTree:
    def __init__(self, root: int, path: tuple[int, ...] = (), names: tuple[str, ...] = ()):
        self.root = int(root)
        self._path = path
        self._names = names

    def sequence(self, name: str) -> np.random.SeedSequence:
        return np.random.SeedSequence(entropy=self.root, spawn_key=self._path + (stable_key(name),))

    def child(self, name: str) -> np.random.Generator:
        return np.random.Generator(np.random.PCG64(self.sequence(name)))

    def subtree(self, name: str) -> "SeedTree":
        return SeedTree(self.root, self._path + (stable_key(name),), self._names + (name,))

    def __repr__(self) -> str:
        return f"SeedTree(root={self.root}, path={'/'.join(self._names) or '<root>'})"


def rng_state(gen: np.random.Generator) -> str:
    return json.dumps(gen.bit_generator.state, sort_keys=True)


def set_rng_state(gen: np.random.Generator, state: str | dict[str, Any] | np.ndarray) -> None:
    if isinstance(state, np.ndarray):
        state = str(state)
    gen.bit_generator.state = json.loads(state) if isinstance(state, str) else state
