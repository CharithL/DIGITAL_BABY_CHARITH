"""RunLog: everything a run leaves behind, in ``runs/<run_id>/``.

* ``config.yaml``      the full frozen config plus run metadata
* ``steps_<chunk>.npz`` per-step records, one file per ``chunk_steps`` steps
* ``events.jsonl``     state changes, interventions, probes, checkpoints
* ``metrics.json``     end-of-run metrics (deterministic)
* ``timing.json``      wall time per 1,000 steps (kept apart so logs stay byte-identical)
* ``ckpt_<step>.npz``  complete agent/world state

npz files are written with fixed zip timestamps so the same seed gives byte-identical logs.
"""
from __future__ import annotations

import io
import json
import os
import time
import zipfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from .config import Stage0Config


def to_native(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_native(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_native(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def save_npz(path: str | os.PathLike, arrays: Mapping[str, Any]) -> None:
    """Deterministic ``.npz``: sorted members, fixed timestamps, no pickles."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(arrays):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            zf.writestr(info, buf.getvalue())
    os.replace(tmp, path)


def dumps_line(obj: Any) -> str:
    return json.dumps(to_native(obj), sort_keys=True, separators=(",", ":"))


class RunLog:
    def __init__(self, out_dir: str | os.PathLike, cfg: Stage0Config,
                 meta: Mapping[str, Any] | None = None, chunk_steps: int = 1000):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        for stale in list(self.dir.glob("steps_*.npz")) + list(self.dir.glob("ckpt_*.npz")):
            stale.unlink()
        self.chunk_steps = int(chunk_steps)
        self.meta = dict(meta or {})
        doc = {"meta": to_native(self.meta), "config": cfg.to_dict()}
        with open(self.dir / "config.yaml", "w", encoding="utf-8", newline="\n") as fh:
            yaml.safe_dump(doc, fh, sort_keys=True, default_flow_style=False)
        self._events = open(self.dir / "events.jsonl", "w", encoding="utf-8", newline="\n")
        self._rows: dict[str, list[Any]] = {}
        self._n_rows = 0
        self._chunk_start: int | None = None
        self._metrics: dict[str, Any] = {}
        self._wall: list[float] = []
        self._t_start = time.perf_counter()
        self._t_chunk = self._t_start
        self._steps_seen = 0
        self.closed = False

    # per-step records -----------------------------------------------------------------
    def step(self, t: int, record: Mapping[str, Any]) -> None:
        if self._chunk_start is None:
            self._chunk_start = t
        if self._n_rows == 0:
            self._rows = {k: [] for k in record}
            self._rows["t"] = []
        elif set(record) | {"t"} != set(self._rows):
            raise KeyError(f"step record keys changed at t={t}")
        self._rows["t"].append(t)
        for k, v in record.items():
            self._rows[k].append(v)
        self._n_rows += 1
        self._steps_seen += 1
        if self._steps_seen % 1000 == 0:
            now = time.perf_counter()
            self._wall.append(now - self._t_chunk)
            self._t_chunk = now
        if self._n_rows >= self.chunk_steps:
            self._flush()

    def _flush(self) -> None:
        if self._n_rows == 0:
            return
        arrays = {}
        for k, values in self._rows.items():
            arr = np.asarray(values)
            if arr.dtype.kind == "f":
                arr = arr.astype(np.float32)
            elif arr.dtype.kind in "iu":
                arr = arr.astype(np.int32)
            arrays[k] = arr
        chunk = self._chunk_start // self.chunk_steps
        save_npz(self.dir / f"steps_{chunk:05d}.npz", arrays)
        self._rows = {}
        self._n_rows = 0
        self._chunk_start = None

    # events, metrics, checkpoints -------------------------------------------------------
    def event(self, t: int, kind: str, **data: Any) -> None:
        self._events.write(dumps_line({"t": int(t), "type": kind, **data}) + "\n")

    def metrics(self, values: Mapping[str, Any]) -> None:
        self._metrics.update(to_native(values))

    def checkpoint(self, step: int, arrays: Mapping[str, Any]) -> Path:
        path = self.dir / f"ckpt_{int(step):07d}.npz"
        save_npz(path, arrays)
        self.event(step, "checkpoint", file=path.name)
        return path

    # whole-run checkpoints (exposure ladder; resume after a crash) ------------------------
    def __getstate__(self) -> dict[str, Any]:
        """Pickled with the run state: the open events file is replaced by its length, so a
        resumed run truncates it back to the checkpoint and appends exactly what an uninterrupted
        run would have written."""
        self._events.flush()
        state = dict(self.__dict__)
        state["_events"] = None
        state["_events_bytes"] = self._events.tell()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        nbytes = state.pop("_events_bytes")
        self.__dict__.update(state)
        fh = open(self.dir / "events.jsonl", "r+", encoding="utf-8", newline="\n")
        fh.seek(nbytes)
        fh.truncate()
        self._events = fh
        self._t_start = self._t_chunk = time.perf_counter()   # wall timing restarts on resume

    @property
    def wall_per_1000(self) -> list[float]:
        return list(self._wall)

    def close(self) -> None:
        if self.closed:
            return
        self._flush()
        self._events.close()
        with open(self.dir / "metrics.json", "w", encoding="utf-8", newline="\n") as fh:
            json.dump(self._metrics, fh, sort_keys=True, indent=1)
        total = time.perf_counter() - self._t_start
        timing = {
            "steps": self._steps_seen,
            "total_wall_s": total,
            "wall_s_per_1000_steps": self._wall,
            "mean_wall_s_per_1000_steps": (float(np.mean(self._wall)) if self._wall
                                           else total * 1000.0 / max(self._steps_seen, 1)),
        }
        with open(self.dir / "timing.json", "w", encoding="utf-8", newline="\n") as fh:
            json.dump(timing, fh, indent=1)
        self.closed = True


def load_steps(run_dir: str | os.PathLike) -> dict[str, np.ndarray]:
    """Concatenate every ``steps_*.npz`` chunk of a run."""
    files = sorted(Path(run_dir).glob("steps_*.npz"))
    parts: dict[str, list[np.ndarray]] = {}
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            for k in z.files:
                parts.setdefault(k, []).append(z[k])
    return {k: np.concatenate(v) for k, v in parts.items()}


def load_events(run_dir: str | os.PathLike) -> list[dict[str, Any]]:
    with open(Path(run_dir) / "events.jsonl", "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
