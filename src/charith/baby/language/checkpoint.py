"""Save and restore CHARITH's learned state (Stage A + Stage B), and rebuild it from nursery logs.

A checkpoint is one pickle file holding the whole ``InfantMind`` (the Stage A ``SequenceLearner``
and the Stage B ``WordLearner``, with the configs they were built with) plus metadata, and a
readable JSON sidecar with the same metadata. Pickle is used because the learners are plain
Python objects of counters; load only checkpoints you made yourself (pickle runs code).

Rules this module keeps:

* **Never overwrite.** ``save_mind`` refuses an existing path unless ``overwrite=True`` is passed
  on purpose (a rolling file such as the face's own ``mind.pkl``). Experiments save new files.
* **Lineage.** Each checkpoint lists every nursery session the mind lived through (seed, run
  folder, caregiver, turns, bindings after it), carried forward from the checkpoint it came from.
* **Perception must match.** A mind's word meanings are bound to perceptual codes, which depend
  on the nursery's ``world.code_seed``. Loading with a different ``code_seed`` is refused.

``rebuild_mind_from_logs`` recovers a mind from runs that never saved one: it replays each
session's logged caregiver turns, with the same seed and config, into a fresh mind, and checks
turn by turn that CHARITH did exactly what the log says it did. That holds only if the code that
drives CHARITH (infant, world, learners) behaves as it did when the log was written; the check
reports the first turn where it doesn't.
"""
from __future__ import annotations

import copy
import datetime as _dt
import json
import pickle
import tempfile
from pathlib import Path
from typing import Any, Iterable

from .config import load_config as stageA_config
from .sequence import SequenceLearner
from .words import InfantMind, WordLearner

VERSION = 2
FORMAT = "charith-mind"


def new_mind(a_over: dict | None = None, b_over: dict | None = None) -> InfantMind:
    from .stageb import stageB_config
    seq = SequenceLearner(stageA_config(overrides=a_over))
    return InfantMind(seq, WordLearner(stageB_config(b_over), seq))


def mind_stats(mind: InfantMind) -> dict:
    w = mind.words
    return {"bindings": int(w.n_events), "words_bound": len(w.n_bound),
            "utterances_heard": int(mind.seq.utterances_heard),
            "units_heard": int(mind.seq.units_heard), "gate_log": dict(w.gate_log)}


def save_mind(path: str | Path, mind: InfantMind, *, code_seed: int | None, git_commit: str | None,
              sessions: Iterable[dict] = (), note: str = "", parent: str | None = None,
              perception: dict | None = None, overwrite: bool = False) -> dict:
    """Write ``path`` (pickle) and ``path + '.json'`` (metadata). Returns the metadata."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; checkpoints are never overwritten (pick a new name)")
    meta = {
        "format": FORMAT, "version": VERSION, "code_seed": code_seed, "git_commit": git_commit,
        "saved_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "note": note, "parent": parent, "sessions": list(sessions),
        # The perceptual codes the words are bound to: {"shape_codes": {...}, "colour_codes": {...}}.
        "perception": perception,
        "stageA_config": {"flags": mind.seq.flags, "params": mind.seq.p},
        "stageB_config": {"flags": mind.words.f, "params": mind.words.p},
        "stats": mind_stats(mind),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump({**meta, "mind": mind}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
    side = path.with_name(path.name + ".json")
    side.write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    return meta


def load_mind(path: str | Path, code_seed: int | None = None) -> tuple[InfantMind, dict]:
    """Load a checkpoint you made. Returns ``(mind, metadata)``. Reads version 1 files (the face's
    first format) too. Refuses a mind whose ``code_seed`` differs from the one given."""
    with open(path, "rb") as fh:
        saved = pickle.load(fh)
    if not isinstance(saved, dict) or saved.get("version") not in (1, VERSION):
        raise ValueError(f"{path}: not a CHARITH mind checkpoint")
    if code_seed is not None and saved.get("code_seed") != code_seed:
        raise ValueError(f"{path}: mind saved with code_seed {saved.get('code_seed')}, not {code_seed} "
                         "(its words are bound to other perceptual codes)")
    meta = {k: v for k, v in saved.items() if k != "mind"}
    meta.setdefault("sessions", [])
    meta.setdefault("perception", None)
    return saved["mind"], meta


def perception_of(world: Any) -> dict:
    """The codes a nursery world gives CHARITH (for ``save_mind(perception=...)`` and checks)."""
    return {"shape_codes": dict(world._shape_code), "colour_codes": dict(world._colour_code)}


def check_perception(meta: dict, world: Any) -> None:
    """Refuse a mind whose words are bound to codes this world doesn't produce (for example a
    brain raised in the mixed-colours nursery, loaded into the default one)."""
    want = meta.get("perception")
    if want is None:
        return
    have = perception_of(world)
    for kind in ("shape_codes", "colour_codes"):
        for name, code in want[kind].items():
            if name in have[kind] and have[kind][name] != code:
                raise ValueError(f"this nursery codes {kind[:-6]} {name!r} as {have[kind][name]}, the mind "
                                 f"learned it as {code}: use the nursery config the mind was raised in")


# ---------------------------------------------------------------------- rebuild from logs
INFANT_KEYS = ("gaze", "action", "action_target", "vocalisation", "heard")


def _read_steps(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def rebuild_mind_from_logs(session_dirs: Iterable[str | Path], mind: InfantMind | None = None,
                           check: bool = True, stop_on_mismatch: bool = True) -> tuple[InfantMind, dict]:
    """Replay each logged session (in the order given) into ``mind`` (a fresh one by default).

    Each folder must hold ``header.json`` and ``steps.jsonl`` from ``run_session``. The session is
    re-run with its own config and seed, its caregiver replaced by a replay of its own logged
    caregiver turns, so CHARITH hears and sees exactly what it did then. With ``check``, every
    turn's infant record (gaze, action, babble, what it heard) must match the log."""
    from ..nursery.session import run_session

    mind = mind or new_mind()
    report: dict[str, Any] = {"sessions": [], "ok": True, "perception": None}
    for d in session_dirs:
        d = Path(d)
        header = json.loads((d / "header.json").read_text(encoding="utf-8"))
        cfg = copy.deepcopy(header["config"])
        cfg["caregiver"]["backend"] = "replay"
        cfg["caregiver"]["replay_log"] = str(d / "steps.jsonl")
        logged = _read_steps(d / "steps.jsonl")
        cfg["steps"] = len(logged)
        with tempfile.TemporaryDirectory() as tmp:
            run_session(cfg, int(header["seed"]), tmp, learners=[mind])
            redo = _read_steps(Path(tmp) / "steps.jsonl")
        first_bad = None
        if check:
            for a, b in zip(logged, redo):
                if any(a["infant"].get(k) != b["infant"].get(k) for k in INFANT_KEYS) \
                        or a.get("world") != b.get("world"):
                    first_bad = a["t"]
                    break
            if first_bad is None and len(logged) != len(redo):
                first_bad = min(len(logged), len(redo)) + 1
        row = {"run": str(d), "seed": int(header["seed"]), "turns": len(logged),
               "logged_commit": header.get("git_commit"), "logged_backend": header.get("caregiver_backend"),
               "logged_model": header.get("caregiver_model"), "config_digest": header.get("config_digest"),
               "code_seed": cfg["world"].get("code_seed"), "matched": first_bad is None,
               "first_mismatch_turn": first_bad, "bindings_after": int(mind.words.n_events)}
        report["sessions"].append(row)
        p = {"shape_codes": header.get("shape_codes"), "colour_codes": header.get("colour_codes")}
        if report["perception"] is None:
            report["perception"] = p
        elif report["perception"] != p:
            report["ok"] = False
            row["perception_changed"] = True
        if first_bad is not None:
            report["ok"] = False
            if stop_on_mismatch:
                break
    return mind, report
