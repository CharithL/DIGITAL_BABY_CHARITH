"""The caregiver: the parent, never the brain.

Three interchangeable backends give one ``CaregiverTurn`` per nursery turn:

* ``OllamaCaregiver``: a local LLM (Ollama ``/api/chat``) asked for structured JSON: what it is
  attending to, what it says, and one optional action. Free; the project's default.
* ``ScriptedCaregiver``: a rule-based parent with follow-in labelling. No model needed, fully
  deterministic per seed. Used for tests, quick runs and as a control.
* ``ReplayCaregiver``: replays the caregiver turns of an earlier session verbatim, whatever CHARITH
  does now. This is the "recorded speech" control for the live-versus-replay ablation.

Every backend sees the same ``CaregiverView``: the full scene with names (the parent may know
everything), what CHARITH visibly did and said, and where CHARITH is looking, unless
``caregiver_sees_gaze`` is off. What the caregiver returns is logged; only its utterance (as
sound) and its action (as a change in the world) ever reach CHARITH.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .world import CAREGIVER_ACTIONS


@dataclass
class CaregiverView:
    t: int
    scene: list[dict]
    baby_looking_at: str | None      # object id, "you" (the caregiver's face), or None if not visible
    baby_did: str | None             # plain description of CHARITH's hand action this turn
    baby_action: dict | None         # {"type": ..., "object": id}
    baby_said: str | None
    events: list[dict]
    history: list[dict]
    support: float


@dataclass
class CaregiverTurn:
    attending_to: str | None
    utterance: str | None
    action: dict | None
    backend: str
    latency_s: float = 0.0
    error: str | None = None
    raw: str | None = None
    meta: dict = field(default_factory=dict)

    def to_log(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------- scripted
class BareWords:
    """Flag ``caregiver_bare_words``: now and then the caregiver says one word on its own.

    Parents often do this ("Blue!", "Ball."): in infant-directed speech about one utterance in ten
    is a single word, and isolated words help infants find words in running speech. CHARITH's
    Stage A learner can only use its ``known_words`` cue when a word is heard alone. The choice of
    turn is made in code (with its own random stream, so switching the flag off reproduces earlier
    runs exactly); the word itself is the caregiver's choice."""

    def __init__(self, cfg: dict, seed: Any):
        self.on = bool(cfg["flags"]["caregiver_bare_words"])
        self.rate = float(cfg["caregiver"]["bare_word_rate"])
        self.rng = np.random.default_rng(seed if isinstance(seed, np.random.SeedSequence) else [int(seed), 0xBA2E])

    def now(self) -> bool:
        return self.on and self.rng.random() < self.rate

    def pick(self, items: list[str]) -> str:
        return items[int(self.rng.integers(len(items)))]


class ScriptedCaregiver:
    name = "scripted"

    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.c = cfg["caregiver"]
        self.actions_on = cfg["flags"]["caregiver_actions"]
        self.rng = rng
        self.focus: str | None = None
        self.bare = BareWords(cfg, rng.bit_generator.seed_seq.spawn(1)[0])  # draws nothing from rng

    def _pick(self, items: list[str]) -> str:
        return items[int(self.rng.integers(len(items)))]

    def turn(self, v: CaregiverView) -> CaregiverTurn:
        objs = {o["id"]: o for o in v.scene}
        visible = [o["id"] for o in v.scene if o["visible_to_baby"]]
        acted_on = (v.baby_action or {}).get("object")
        follow = self.rng.random() < self.c["p_follow"] * v.support
        if v.baby_looking_at == "you" and follow:
            self.focus = None
        elif v.baby_looking_at in objs and follow:
            self.focus = v.baby_looking_at
        elif acted_on in objs and follow:
            self.focus = acted_on
        elif self.focus not in objs or self.rng.random() < 0.2:
            self.focus = self._pick(visible) if visible else None
        attending = self.focus if self.focus else "baby"

        utt = None
        if self.rng.random() < self.c["p_speak"]:
            utt = self._say(v, objs)
            f = objs.get(self.focus) if self.focus else None
            if f is not None and self.bare.now():
                utt = self.bare.pick([f["name"], f["colour"]]) + "!"
        action = None
        if self.actions_on and self.focus and self.rng.random() < self.c["p_act"]:
            action = self._act(v, objs)
        return CaregiverTurn(attending, utt, action, self.name)

    def _say(self, v: CaregiverView, objs: dict) -> str:
        f = objs.get(self.focus) if self.focus else None
        for e in v.events:
            o = objs.get(e.get("obj", ""))
            if o is None:
                continue
            n = o["name"]
            if e["atom"] == "GRASP" and e.get("by") == "infant":
                return self._pick([f"you got the {n}!", f"the {n}! you have the {n}", f"{n}!"])
            if e["atom"] == "DISAPPEAR":
                return self._pick([f"uh oh! where is the {n}?", f"the {n} is gone!"])
            if e["atom"] == "CONTAIN":
                return f"the {n} is in the {objs[e['in']]['name']}"
            if e["atom"] == "SHAKE":
                return f"shake shake! shake the {n}"
            if e["atom"] == "RELEASE" and e.get("by") == "infant":
                return self._pick([f"uh oh, down goes the {n}", f"you dropped the {n}"])
        if v.baby_said:
            tail = f" is that the {f['name']}?" if f else " hello!"
            return f"{v.baby_said}! yes,{tail}"
        if f is None:
            return self._pick(["hi baby!", "hello! are you looking at me?", "peekaboo!"])
        n, col = f["name"], f["colour"]
        same = [o for o in objs.values() if o["name"] == n and o["visible_to_baby"]]
        options = [f"look, the {n}!", f"that's a {col} {n}", f"{n}!", f"do you see the {n}?"]
        if len(same) == 2:
            options.append(f"two {n}s! one, two")
        if "inside" in f["where"]:
            options.append(f"the {n} is in there")
        return self._pick(options)

    def _act(self, v: CaregiverView, objs: dict) -> dict | None:
        f = objs[self.focus]
        hidden = [o["id"] for o in objs.values() if not o["visible_to_baby"] and o["movable"]]
        if hidden and self.rng.random() < 0.5:
            return {"type": "show", "object": self._pick(hidden)}
        r = self.rng.random()
        if not f["movable"]:
            return {"type": "point", "object": f["id"]}
        if "out of the baby's reach" in f["where"]:
            return {"type": "show", "object": f["id"]}
        if r < 0.35 and "hands" not in f["where"]:
            return {"type": "give", "object": f["id"]}
        if r < 0.6:
            return {"type": "point", "object": f["id"]}
        boxes = [o["id"] for o in objs.values() if o["id"] != f["id"] and o["name"] in ("box", "cup")]
        if boxes and "hands" not in f["where"]:
            return {"type": "put_in", "object": f["id"], "target": self._pick(boxes)}
        return {"type": "point", "object": f["id"]}


# ---------------------------------------------------------------------- ollama
SYSTEM_PROMPT = """You are the loving parent of a 9-month-old baby called CHARITH, playing together \
on the nursery floor. The baby does not speak yet; it babbles. You are its caregiver and its \
source of language.

How to talk:
- Speak in short, simple, warm sentences (1 to {max_words} words), the way parents talk to babies.
- Talk about what the baby is looking at or doing right now ("follow-in labelling"). Name the \
thing. Repeat its name often.
- Respond to what the baby just did or said. If it babbles, answer it.
- Use everyday words for the toys: the names given in the scene. Sometimes say colours, "in", \
"on", "up", "down", "more", "one", "two".
- Vary your words. Don't repeat your last sentence, and don't just say a name twice ("ball \
ball"). Use little sentences with small words, the way parents do: "look, the ball!", "you have \
the duck", "that's a cup", "where did it go?".
- Plain English words only: no ids like block2, no symbols, no notes to anyone.
- You may stay silent for a turn (utterance null).

You may also do ONE thing with your hands, or nothing: show (bring a toy close to the baby), \
point (point at a toy), give (put a toy in the baby's hands), put_in (put a toy into the cup or \
box), put_on (put a toy on another toy). Use only the object ids listed in the scene. Most turns \
need no action: act about one turn in five. Never show or give a toy that is already in the \
baby's hands, and leave toys marked "too big to move" where they are.

Scaffolding level: {support:.2f} (1 = follow the baby's attention closely; lower = less help).

Reply with JSON only, matching the schema: attending_to is an object id, or "baby" when you are \
looking at the baby's face."""

BARE_WORD_LINE = ("This turn, say just ONE word on its own: the colour or the name of the toy you "
                  "and the baby are looking at, like \"Blue!\" or \"Ball.\"")

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "attending_to": {"type": "string"},
        "utterance": {"type": ["string", "null"]},
        "action": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": list(CAREGIVER_ACTIONS)},
                "object": {"type": ["string", "null"]},
                "target": {"type": ["string", "null"]},
            },
            "required": ["type"],
        },
    },
    "required": ["attending_to", "utterance", "action"],
}


def build_user_message(v: CaregiverView) -> str:
    lines = [f"Turn {v.t}.", "Scene (id: what, where):"]
    for o in v.scene:
        fixed = "" if o.get("movable", True) else " (too big to move)"
        say = f" (say \"{o['name']}\")" if o["id"] != o["name"] else ""
        lines.append(f"- {o['id']}: {o['colour']} {o['name']}{say}{fixed}, {o['where']}")
    if v.baby_looking_at is None:
        lines.append("You can't see where the baby is looking.")
    elif v.baby_looking_at == "you":
        lines.append("The baby is looking at your face.")
    else:
        lines.append(f"The baby is looking at: {v.baby_looking_at}.")
    lines.append(f"The baby {v.baby_did}." if v.baby_did else "The baby's hands are still.")
    lines.append(f'The baby babbled: "{v.baby_said}".' if v.baby_said else "The baby is quiet.")
    if v.history:
        lines.append("Recent turns (oldest first):")
        for h in v.history:
            lines.append(f"- turn {h['t']}: baby looked at {h['baby_looking_at']}, "
                         f"did {h['baby_did'] or 'nothing'}, said {h['baby_said'] or 'nothing'}; "
                         f"you said {h['utterance'] or 'nothing'}")
    lines.append("Your turn. JSON only.")
    return "\n".join(lines)


_BAD_SPEECH = re.compile(r"[^A-Za-z0-9 ,.!?'\-]")


def check_utterance(utt: str, max_words: int) -> str | None:
    """Why an utterance can't be spoken to CHARITH, or None if it can.

    Only plain English speech may reach the infant: no JSON debris, ids, symbols, other scripts or
    run-on loops (all seen in the first live run, change of 2026-12-16)."""
    if _BAD_SPEECH.search(utt):
        return "utterance has characters that aren't plain speech"
    if re.search(r"[A-Za-z]\d|\d[A-Za-z]", utt):
        return "utterance contains an id"
    n = len(utt.split())
    if n > max_words:
        return f"utterance has {n} words, more than max_words={max_words}"
    return None


def parse_reply(text: str, object_ids: set[str], max_words: int = 8
                ) -> tuple[str | None, str | None, dict | None, str | None]:
    """Validate an LLM reply. Returns attending_to, utterance, action, error.

    A rejected utterance is dropped (the caregiver says nothing that turn) and the error is logged;
    a valid attending_to and action in the same reply are kept."""
    try:
        d = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, None, None, f"bad JSON: {exc.msg}"
    if not isinstance(d, dict):
        return None, None, None, "reply is not a JSON object"
    att = d.get("attending_to")
    err = None
    if att not in object_ids and att != "baby":
        err, att = f"attending_to {att!r} is not an object id or 'baby'", None
    utt = d.get("utterance")
    utt = utt.strip() if isinstance(utt, str) and utt.strip() else None
    if utt is not None:
        bad = check_utterance(utt, max_words)
        if bad:
            err, utt = f"{err}; {bad}" if err else bad, None
    act = d.get("action")
    if not isinstance(act, dict) or act.get("type") in (None, "none"):
        act = None
    else:
        act = {k: act.get(k) for k in ("type", "object", "target") if act.get(k) is not None}
    return att, utt, act, err


class OllamaCaregiver:
    name = "ollama"

    def __init__(self, cfg: dict, rng: np.random.Generator, seed: int = 0):
        self.c = cfg["caregiver"]
        self.o = cfg["caregiver"]["ollama"]
        self.actions_on = cfg["flags"]["caregiver_actions"]
        self.seed = seed
        self.rng = rng
        self.recent_actions: list[tuple[int, str, str | None]] = []
        self.bare = BareWords(cfg, seed)
        self.bare_turn = False
        self.system = SYSTEM_PROMPT.format(max_words=self.c["max_words"], support=self.c["support"])
        if not self.actions_on:
            self.system += "\nToday you only talk: always use action type none."

    def limit_action(self, t: int, act: dict | None) -> tuple[dict | None, dict | None]:
        """Keep the LLM's hands in check, in code, since prompting alone did not.

        Live runs (2026-12-16) showed both qwen2.5:7b and qwen3:14b acting on 99 of 100 turns,
        pinning CHARITH's attention (gaze switch rate 0.06) and crowding out its own actions. An
        action is kept with probability ``llm_action_rate`` and only if the same action on the same
        object was not done in the last ``llm_action_cooldown`` turns. A dropped action is logged
        in ``meta.suppressed_action``."""
        if act is None:
            return None, None
        key = (act.get("type"), act.get("object"))
        cd = int(self.c["llm_action_cooldown"])
        if any(t - tt <= cd and (a, o) == key for tt, a, o in self.recent_actions):
            return None, {**act, "reason": "cooldown"}
        if self.rng.random() >= float(self.c["llm_action_rate"]):
            return None, {**act, "reason": "rate"}
        self.recent_actions = [x for x in self.recent_actions if t - x[0] <= cd] + [(t, *key)]
        return act, None

    def request_body(self, v: CaregiverView) -> dict:
        user = build_user_message(v)
        if self.bare_turn:
            user = user.replace("Your turn. JSON only.", BARE_WORD_LINE + "\nYour turn. JSON only.")
        body = {
            "model": self.o["model"],
            "messages": [{"role": "system", "content": self.system},
                         {"role": "user", "content": user}],
            "stream": False,
            "format": RESPONSE_SCHEMA,
            "options": {"temperature": self.o["temperature"], "seed": self.seed + v.t,
                        "num_predict": self.o["num_predict"]},
        }
        if self.o["think"] is not None:
            body["think"] = self.o["think"]
        return body

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(self.o["host"].rstrip("/") + "/api/chat",
                                     data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.o["timeout_s"]) as resp:
            return json.loads(resp.read().decode())

    def turn(self, v: CaregiverView) -> CaregiverTurn:
        self.bare_turn = self.bare.now()
        body = self.request_body(v)
        ids = {o["id"] for o in v.scene}
        err, raw, meta = None, None, {}
        t0 = time.monotonic()
        for _ in range(int(self.o["retries"]) + 1):
            try:
                resp = self._post(body)
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                err = f"request failed: {exc}"
                continue
            raw = (resp.get("message") or {}).get("content", "")
            meta = {k: resp.get(k) for k in ("model", "eval_count", "prompt_eval_count", "total_duration")}
            if self.bare_turn:
                meta["bare_word_asked"] = True
            att, utt, act, err = parse_reply(raw, ids, int(self.c["max_words"]))
            if err is None or att is not None or utt is not None:
                if not self.actions_on:
                    act = None
                act, why = self.limit_action(v.t, act)
                if why:
                    meta = {**meta, "suppressed_action": why}
                return CaregiverTurn(att, utt, act, self.name, time.monotonic() - t0, err, raw, meta)
        # Every attempt failed: the caregiver says and does nothing this turn, and the log says why.
        return CaregiverTurn(None, None, None, self.name, time.monotonic() - t0, err, raw, meta)


# ---------------------------------------------------------------------- replay
class ReplayCaregiver:
    """Plays back the caregiver turns of a recorded session, blind to what CHARITH does now."""
    name = "replay"

    def __init__(self, path: str):
        self.turns: list[dict] = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                self.turns.append(rec["caregiver"])
        if not self.turns:
            raise ValueError(f"no caregiver turns in {path}")
        self.source = path

    def turn(self, v: CaregiverView) -> CaregiverTurn:
        rec = self.turns[(v.t - 1) % len(self.turns)]
        return CaregiverTurn(rec.get("attending_to"), rec.get("utterance"), rec.get("action"),
                             self.name, meta={"replayed_from": self.source, "replayed_turn": v.t})


def make_caregiver(cfg: dict, rng: np.random.Generator, seed: int):
    b = cfg["caregiver"]["backend"]
    if b == "scripted":
        return ScriptedCaregiver(cfg, rng)
    if b == "ollama":
        return OllamaCaregiver(cfg, rng, seed)
    return ReplayCaregiver(cfg["caregiver"]["replay_log"])
