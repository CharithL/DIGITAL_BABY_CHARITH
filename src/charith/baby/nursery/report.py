"""Summary measures of a nursery session, computed from its step records.

``python scripts/nursery_report.py <run folder>`` recomputes them from ``steps.jsonl``.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path


def summarise(records: list[dict]) -> dict:
    n = len(records)
    if n == 0:
        return {"turns": 0}
    utts = [r["caregiver"]["utterance"] for r in records if r["caregiver"]["utterance"]]
    words = [w for u in utts for w in re.findall(r"[a-z']+", u.lower())]
    m = lambda k: sum(r["measures"][k] for r in records)
    lat = [r["caregiver"]["latency_s"] for r in records if r["caregiver"]["backend"] == "ollama"]
    gaze = Counter(r["infant"]["gaze"] for r in records)
    moved_prev = [{e["obj"] for side in ("infant", "caregiver") for e in r["events"][side]
                   if e["atom"] in ("MOVE", "GRASP", "RELEASE", "SHAKE", "APPEAR")} for r in records]
    on_moved = sum(1 for i in range(1, n) if records[i]["infant"]["gaze"] in moved_prev[i - 1])
    switches = sum(1 for i in range(1, n) if records[i]["infant"]["gaze"] != records[i - 1]["infant"]["gaze"])
    acted = sum(1 for r in records if r["infant"]["action"] != "none" or r["infant"]["vocalisation"])
    return {
        "turns": n,
        "caregiver_utterances": len(utts),
        "mean_words_per_utterance": round(len(words) / len(utts), 2) if utts else 0.0,
        "caregiver_vocabulary": len(set(words)),
        "top_words": dict(Counter(words).most_common(15)),
        "joint_attention_rate": round(m("joint_attention") / n, 3),
        "follow_in_label_rate": round(m("follow_in_label") / max(len(utts), 1), 3),
        "responsive_rate": round(m("responsive") / max(acted, 1), 3),
        "contingent_rate": round(m("contingent") / n, 3),
        "gate_candidates": m("gate_candidate"),
        "infant_actions": sum(1 for r in records if r["infant"]["action"] != "none"),
        "infant_vocalisations": sum(1 for r in records if r["infant"]["vocalisation"]),
        "infant_gaze_share": {k: round(v / n, 3) for k, v in gaze.most_common()},
        "gaze_on_moved_rate": round(on_moved / max(n - 1, 1), 3),
        "gaze_switch_rate": round(switches / max(n - 1, 1), 3),
        "mean_dominance": round(sum(r["infant"]["dominance"] for r in records) / n, 3),
        "effect_atoms": dict(Counter(e["atom"] for r in records
                                     for side in ("infant", "caregiver") for e in r["events"][side])),
        "caregiver_errors": sum(1 for r in records if r["caregiver"]["error"]),
        "caregiver_action_errors": sum(1 for r in records if r["caregiver_action_error"]),
        "mean_llm_latency_s": round(sum(lat) / len(lat), 2) if lat else None,
    }


def load_steps(run_dir: str | Path) -> list[dict]:
    with open(Path(run_dir) / "steps.jsonl", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def transcript(records: list[dict], limit: int | None = None) -> str:
    """Human-readable turn-by-turn transcript."""
    lines = []
    for r in records[:limit]:
        i, c = r["infant"], r["caregiver"]
        baby = f"looks at {i['gaze']} ({i['dominance']:.2f})"
        if i["action"] != "none":
            baby += f", {i['action']} {i['action_target'] or ''}".rstrip()
        if i["vocalisation"]:
            baby += f', says "{i["vocalisation"]}"'
        care = f"attends {c['attending_to']}"
        if c["utterance"]:
            care += f', says "{c["utterance"]}"'
        if r["caregiver_action_applied"]:
            a = r["caregiver_action_applied"]
            care += f", {a['type']} {a.get('object', '')} {a.get('target', '') or ''}".rstrip()
        flags = "".join(s for s, k in (("J", "joint_attention"), ("L", "follow_in_label"),
                                       ("R", "responsive"), ("G", "gate_candidate")) if r["measures"][k])
        lines.append(f"{r['t']:4d} [{flags:4s}] CHARITH {baby} | caregiver {care}")
    return "\n".join(lines)
