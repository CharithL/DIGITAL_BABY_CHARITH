"""One nursery session: CHARITH and the caregiver take turns, and everything is logged.

A turn:

1. CHARITH perceives the room (including what the caregiver did last turn) and hears the
   caregiver's last utterance as a letter stream.
2. CHARITH attends, looks, maybe acts with its hands, maybe babbles.
3. The world applies CHARITH's action.
4. The caregiver sees the scene, what CHARITH visibly did and said, and (if allowed) where it is
   looking, and replies with attention, speech and maybe an action.
5. The world applies the caregiver's action. Its speech is heard next turn.

The run folder holds ``header.json`` (config, seed, commit, code maps), ``steps.jsonl`` (one
record per turn: what each party attended to, did and said, and the effect events) and
``summary.json`` (``report.summarise``).
"""
from __future__ import annotations

import datetime as _dt
import json
import re
import subprocess
import threading
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .caregiver import CaregiverTurn, CaregiverView, make_caregiver
from .config import REPO_ROOT, digest
from .infant import FACE, Infant, Learner, hear
from .report import summarise
from .world import Nursery


def git_state() -> dict[str, Any]:
    try:
        run = lambda *a: subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True,
                                        text=True, check=True).stdout.strip()
        return {"git_commit": run("rev-parse", "HEAD"), "git_dirty": bool(run("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}


def _words(text: str | None) -> set[str]:
    return set(re.findall(r"[a-z]+", (text or "").lower()))


def _names_in(text: str | None, name: str) -> bool:
    w = _words(text)
    return name in w or f"{name}s" in w


def describe_infant(events: list[dict], action: str, target: str | None, world: Nursery) -> str | None:
    name = lambda oid: world.objects[oid].name
    for e in events:
        if e["atom"] == "GRASP":
            return f"grabbed the {name(e['obj'])}"
        if e["atom"] == "CONTAIN":
            return f"dropped the {name(e['obj'])} into the {name(e['in'])}"
        if e["atom"] == "RELEASE":
            return f"dropped the {name(e['obj'])}"
        if e["atom"] == "SHAKE":
            return f"shook the {name(e['obj'])}"
        if e["atom"] == "MOVE":
            return f"pushed the {name(e['obj'])}"
    if action != "none" and target:
        return f"reached toward the {name(target)} but couldn't get it"
    return None


def run_session(cfg: dict, seed: int, out_dir: str | Path | None = None,
                learners: list[Learner] | None = None, caregiver: Any = None, *,
                on_step: Callable[[dict], None] | None = None,
                stop: threading.Event | None = None) -> dict:
    ss = np.random.SeedSequence(seed)
    r_world, r_infant, r_care = (np.random.default_rng(s) for s in ss.spawn(3))
    world = Nursery(cfg, r_world)
    infant = Infant(cfg, r_infant, learners)
    flags = cfg["flags"]
    if caregiver is None and flags["caregiver"]:
        caregiver = make_caregiver(cfg, r_care, seed)
    hist: deque = deque(maxlen=int(cfg["caregiver"]["history_turns"]))

    header = {
        "kind": "nursery_session", "seed": seed, "config": cfg, "config_digest": digest(cfg),
        "caregiver_backend": getattr(caregiver, "name", None),
        "caregiver_model": cfg["caregiver"]["ollama"]["model"] if getattr(caregiver, "name", "") == "ollama" else None,
        "slot_to_object": {str(k): v for k, v in sorted(world.slot_to_oid.items())},
        "shape_codes": world._shape_code, "colour_codes": world._colour_code,
        "started_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), **git_state(),
    }
    out = Path(out_dir) if out_dir else None
    fh = None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "header.json").write_text(json.dumps(header, indent=1))
        fh = open(out / "steps.jsonl", "w", encoding="utf-8")

    records: list[dict] = []
    heard, spoke = "", False
    try:
        for t in range(1, int(cfg["steps"]) + 1):
            if stop is not None and stop.is_set():
                break
            percept = world.infant_percept()
            it = infant.step(t, percept, heard, spoke)
            gaze_oid = FACE if it.gaze == FACE else world.slot_to_oid[it.gaze]
            tgt_oid = world.slot_to_oid[it.action_target] if it.action_target is not None else None
            world.begin_turn()
            ev_inf = world.apply_infant(it.action, tgt_oid)
            did = describe_infant(ev_inf, it.action, tgt_oid, world)

            if caregiver is not None:
                looking = None
                if flags["caregiver_sees_gaze"]:
                    looking = "you" if gaze_oid == FACE else gaze_oid
                acted_on = next((e["obj"] for e in ev_inf), tgt_oid)
                view = CaregiverView(
                    t=t, scene=world.caregiver_view(), baby_looking_at=looking, baby_did=did,
                    baby_action={"type": it.action, "object": acted_on} if it.action != "none" else None,
                    baby_said=it.vocalisation, events=ev_inf, history=list(hist),
                    support=float(cfg["caregiver"]["support"]))
                ct = caregiver.turn(view)
            else:
                ct = CaregiverTurn(None, None, None, "none")
            act = ct.action if flags["caregiver_actions"] else None
            visible_gaze = ct.attending_to if ct.attending_to in world.objects else None
            world.caregiver_gaze = visible_gaze if flags["infant_sees_caregiver_gaze"] else None
            ev_cg, act_err = world.apply_caregiver(act) if caregiver is not None else ([], None)

            # Measures (diagnostics for later stages; nothing here trains anything).
            gaze_name = world.objects[gaze_oid].name if gaze_oid != FACE else None
            joint = (ct.attending_to == gaze_oid) or (gaze_oid == FACE and ct.attending_to == "baby")
            label = bool(gaze_name and _names_in(ct.utterance, gaze_name))
            acted = it.action != "none" or it.vocalisation is not None
            obj_acted = next((e["obj"] for e in ev_inf), tgt_oid)
            responsive = acted and bool(
                (obj_acted and _names_in(ct.utterance, world.objects[obj_acted].name))
                or (it.vocalisation and it.vocalisation in _words(ct.utterance))
                or (obj_acted and act and act.get("object") == obj_acted))
            # Contingent: the caregiver's focus is on what CHARITH just looked at or acted on, and
            # the caregiver could have seen it (a replayed caregiver never can).
            seen_by_cg = set()
            if caregiver is not None and ct.backend != "replay":
                seen_by_cg = {x for x in (view.baby_looking_at, obj_acted if it.action != "none" else None) if x}
            contingent = ct.attending_to in seen_by_cg
            dominance = it.attention[it.gaze]
            # Stage B's three conditions for storing a word-thing pair, measured (not acted on):
            # the thing dominates CHARITH's attention, the caregiver attends to it too, and the
            # exchange responds to what CHARITH did. Here it must also be named.
            gate = gaze_oid != FACE and dominance >= 0.5 and joint and contingent and label
            top = sorted(it.attention.items(), key=lambda kv: -kv[1])[:3]
            rec = {
                "t": t,
                "infant": {
                    "gaze": gaze_oid, "gaze_slot": it.gaze if it.gaze != FACE else None,
                    "attention_top": [[FACE if k == FACE else world.slot_to_oid[k], p] for k, p in top],
                    "dominance": dominance, "action": it.action, "action_target": tgt_oid,
                    "vocalisation": it.vocalisation, "heard": it.heard, "n_visible": len(percept),
                },
                "caregiver": ct.to_log(),
                "caregiver_action_applied": act if act and act_err is None else None,
                "caregiver_action_error": act_err,
                "events": {"infant": ev_inf, "caregiver": ev_cg},
                "measures": {"joint_attention": joint, "follow_in_label": label,
                             "responsive": responsive, "contingent": contingent,
                             "gate_candidate": gate},
                "world": world.snapshot(),
            }
            records.append(rec)
            if fh:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            if on_step is not None:
                on_step(rec)
            hist.append({"t": t, "baby_looking_at": (view.baby_looking_at if caregiver else None) or "unknown",
                         "baby_did": did, "baby_said": it.vocalisation, "utterance": ct.utterance})
            heard = hear(ct.utterance, flags["hear_word_boundaries"])
            spoke = ct.utterance is not None
    finally:
        if fh:
            fh.close()
    summary = summarise(records)
    summary.update({"seed": seed, "config_digest": header["config_digest"],
                    "caregiver_backend": header["caregiver_backend"],
                    "caregiver_model": header["caregiver_model"]})
    if out:
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary
