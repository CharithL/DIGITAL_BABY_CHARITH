"""Nested state trees <-> flat npz-ready arrays (checkpoints of the complete state)."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

_NONE = "__none__"


def flatten(tree: Mapping[str, Any], prefix: str = "") -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for key, value in tree.items():
        if "/" in str(key):
            raise ValueError(f"state key {key!r} may not contain '/'")
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out[f"{path}/__dict__"] = np.array(1)
            out.update(flatten(value, path + "/"))
        elif isinstance(value, (list, tuple)) and value and isinstance(value[0], (np.ndarray, Mapping, list, tuple)):
            out[f"{path}/__len__"] = np.array(len(value))
            out.update(flatten({str(i): v for i, v in enumerate(value)}, path + "/"))
        elif value is None:
            out[path] = np.array(_NONE)
        else:
            out[path] = np.asarray(value)
    return out


def unflatten(arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    root: dict[str, Any] = {}
    for path in sorted(arrays):
        parts = path.split("/")
        node = root
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        leaf = parts[-1]
        value = arrays[path]
        if leaf == "__dict__":
            continue
        if leaf == "__len__":
            node["__len__"] = int(value)
            continue
        if value.dtype.kind == "U" and value.shape == () and str(value) == _NONE:
            node[leaf] = None
        else:
            node[leaf] = value
    return _listify(root)


def _listify(node: Any) -> Any:
    if not isinstance(node, dict):
        return node
    if "__len__" in node:
        n = int(node.pop("__len__"))
        return [_listify(node[str(i)]) for i in range(n)]
    return {k: _listify(v) for k, v in node.items()}
