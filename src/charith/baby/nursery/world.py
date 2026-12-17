"""The nursery: a small grid room with a few toys, CHARITH in a seat and a caregiver beside it.

Two views of one world, kept apart on purpose:

* ``caregiver_view`` is the full scene with object names. The caregiver is the parent and may
  know everything.
* ``infant_percept`` is what CHARITH's core object system delivers: one entry per *visible* object,
  with a tracking slot, shape, colour and size codes (permuted per seed, so no code lines up with
  a word), a place, and whether it moved, is held or is being shown. No names ever reach it.

Every change to the world is reported as an event with an effect atom (MOVE, GRASP, RELEASE,
CONTAIN, SUPPORT, APPEAR, DISAPPEAR, SHAKE). These are the location-free atoms of the causal core,
and the candidates for CHARITH's first verbs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

INFANT_ACTIONS = ("none", "reach", "drop", "push", "shake")
CAREGIVER_ACTIONS = ("none", "show", "point", "give", "put_in", "put_on")
OPAQUE = {"box", "cylinder"}  # containers whose contents can't be seen


@dataclass
class Obj:
    oid: str
    name: str
    shape: str
    colour: str
    size: int
    movable: bool
    container: bool
    pos: tuple[int, int] | None
    home: tuple[int, int]
    inside: str | None = None     # container id
    on: str | None = None         # supporting object id
    held_by: str | None = None    # "infant" | None
    moved: bool = False
    cued: bool = False            # shown or pointed at by the caregiver this turn


@dataclass
class Nursery:
    cfg: dict[str, Any]
    rng: np.random.Generator
    objects: dict[str, Obj] = field(default_factory=dict)
    t: int = 0
    caregiver_gaze: str | None = None  # object id the caregiver is visibly looking at, or None

    def __post_init__(self) -> None:
        w = self.cfg["world"]
        self.width, self.height = w["width"], w["height"]
        self.seat = tuple(w["infant_seat"])
        self.reach = float(w["reach_radius"])
        counts: dict[str, int] = {}
        for o in w["objects"]:
            counts[o["name"]] = counts.get(o["name"], 0) + 1
        seen: dict[str, int] = {}
        for o in w["objects"]:
            seen[o["name"]] = seen.get(o["name"], 0) + 1
            oid = o["name"] if counts[o["name"]] == 1 else f"{o['name']}{seen[o['name']]}"
            at = (int(o["at"][0]), int(o["at"][1]))
            self.objects[oid] = Obj(oid, o["name"], o["shape"], o["colour"], int(o["size"]),
                                    bool(o["movable"]), bool(o["container"]), at, at)
        # Perceptual codes: arbitrary per seed. Slots are stable per object (core object tracking).
        # world.code_seed fixes the codes across sessions, so one CHARITH can live through many
        # sessions with a stable perception (null: codes follow the session seed).
        code_rng = self.rng if w.get("code_seed") is None else np.random.default_rng(int(w["code_seed"]))
        shapes = sorted({o.shape for o in self.objects.values()})
        colours = sorted({o.colour for o in self.objects.values()})
        self._shape_code = dict(zip(shapes, code_rng.permutation(len(shapes)).tolist()))
        self._colour_code = dict(zip(colours, code_rng.permutation(len(colours)).tolist()))
        self._slot = dict(zip(self.objects, code_rng.permutation(len(self.objects)).tolist()))
        self.slot_to_oid = {s: oid for oid, s in self._slot.items()}
        self.n_shapes, self.n_colours = len(shapes), len(colours)

    # ------------------------------------------------------------------ queries
    def visible(self, o: Obj) -> bool:
        cur = o
        while cur.inside is not None:
            box = self.objects[cur.inside]
            if box.shape in OPAQUE:
                return False
            cur = box
        return True

    def place_of(self, o: Obj) -> tuple[int, int]:
        cur = o
        while cur.pos is None:
            cur = self.objects[cur.inside or cur.on]
        return cur.pos

    def reachable(self, o: Obj) -> bool:
        if o.held_by == "infant":
            return True
        x, y = self.place_of(o)
        return math.dist((x, y), self.seat) <= self.reach

    def held(self) -> Obj | None:
        for o in self.objects.values():
            if o.held_by == "infant":
                return o
        return None

    # ------------------------------------------------------------------ turn bookkeeping
    def begin_turn(self) -> None:
        self.t += 1
        for o in self.objects.values():
            o.moved = False
            o.cued = False

    def _detach(self, o: Obj) -> None:
        # Anything inside or on o keeps pointing at o, so it travels with it.
        o.inside = None
        o.on = None

    def _set_place(self, o: Obj, pos: tuple[int, int]) -> None:
        self._detach(o)
        o.pos = pos

    # ------------------------------------------------------------------ infant actions
    def apply_infant(self, action: str, target: str | None) -> list[dict]:
        ev: list[dict] = []
        o = self.objects.get(target) if target else None
        held = self.held()
        if action == "reach" and o is not None and held is None and o.movable \
                and self.visible(o) and self.reachable(o):
            frm = self.place_of(o)
            was_inside = o.inside
            self._set_place(o, self.seat)
            o.held_by, o.moved = "infant", True
            ev.append({"atom": "GRASP", "obj": o.oid, "by": "infant", "from": list(frm)})
            if was_inside:
                ev.append({"atom": "MOVE", "obj": o.oid, "by": "infant", "out_of": was_inside})
        elif action == "drop" and held is not None:
            held.held_by, held.moved = None, True
            if o is not None and o.container and o is not held and self.reachable(o):
                self._detach(held)
                held.pos, held.inside = None, o.oid
                ev.append({"atom": "CONTAIN", "obj": held.oid, "by": "infant", "in": o.oid})
                if not self.visible(held):
                    ev.append({"atom": "DISAPPEAR", "obj": held.oid, "by": "infant"})
            else:
                self._set_place(held, self.seat)
                ev.append({"atom": "RELEASE", "obj": held.oid, "by": "infant", "to": list(self.seat)})
        elif action == "shake" and held is not None:
            held.moved = True
            ev.append({"atom": "SHAKE", "obj": held.oid, "by": "infant"})
        elif action == "push" and o is not None and o.movable and o.held_by is None \
                and o.pos is not None and self.visible(o) and self.reachable(o):
            dx = int(np.sign(o.pos[0] - self.seat[0])) or 1
            dy = int(np.sign(o.pos[1] - self.seat[1])) or -1
            new = (min(max(o.pos[0] + dx, 0), self.width - 1), min(max(o.pos[1] + dy, 0), self.height - 1))
            if new != o.pos:
                ev.append({"atom": "MOVE", "obj": o.oid, "by": "infant", "from": list(o.pos), "to": list(new)})
                self._set_place(o, new)
                o.moved = True
        return ev

    # ------------------------------------------------------------------ caregiver actions
    def apply_caregiver(self, action: dict | None) -> tuple[list[dict], str | None]:
        """Apply a caregiver action. Returns events and an error string if it was invalid."""
        if not action or action.get("type", "none") == "none":
            return [], None
        kind = action.get("type")
        o = self.objects.get(action.get("object") or "")
        if kind not in CAREGIVER_ACTIONS:
            return [], f"unknown action {kind!r}"
        if o is None:
            return [], f"unknown object {action.get('object')!r}"
        ev: list[dict] = []
        if kind == "point":
            if not self.visible(o):
                return [], f"{o.oid} is hidden"
            o.cued = True
            ev.append({"atom": "POINT", "obj": o.oid, "by": "caregiver"})
        elif kind in ("show", "give"):
            if not o.movable:
                return [], f"{o.oid} can't be moved"
            was_visible = self.visible(o)
            if kind == "give":
                held = self.held()
                if held is not None and held is not o:
                    held.held_by = None
                    self._set_place(held, self.seat)
                    ev.append({"atom": "RELEASE", "obj": held.oid, "by": "infant", "to": list(self.seat)})
                self._set_place(o, self.seat)
                o.held_by = "infant"
                ev.append({"atom": "GRASP", "obj": o.oid, "by": "infant", "given": True})
            else:
                if o.held_by == "infant":
                    return [], f"{o.oid} is already in CHARITH's hands"
                near = (self.seat[0], max(self.seat[1] - 1, 0))
                self._set_place(o, near)
                ev.append({"atom": "MOVE", "obj": o.oid, "by": "caregiver", "to": list(near)})
            o.moved, o.cued = True, True
            if not was_visible:
                ev.append({"atom": "APPEAR", "obj": o.oid, "by": "caregiver"})
        elif kind in ("put_in", "put_on"):
            tgt = self.objects.get(action.get("target") or "")
            if tgt is None or tgt is o:
                return [], f"bad target {action.get('target')!r}"
            if not o.movable:
                return [], f"{o.oid} can't be moved"
            if kind == "put_in" and not tgt.container:
                return [], f"{tgt.oid} is not a container"
            if tgt.inside == o.oid or tgt.on == o.oid:
                return [], "circular placement"
            o.held_by = None
            self._detach(o)
            o.pos = None
            if kind == "put_in":
                o.inside = tgt.oid
                ev.append({"atom": "CONTAIN", "obj": o.oid, "by": "caregiver", "in": tgt.oid})
                if not self.visible(o):
                    ev.append({"atom": "DISAPPEAR", "obj": o.oid, "by": "caregiver"})
            else:
                o.on = tgt.oid
                ev.append({"atom": "SUPPORT", "obj": o.oid, "by": "caregiver", "on": tgt.oid})
            o.moved = True
        return ev, None

    # ------------------------------------------------------------------ views
    def infant_percept(self) -> list[dict]:
        out = []
        for oid, o in self.objects.items():
            if not self.visible(o):
                continue
            x, y = self.place_of(o)
            out.append({"slot": self._slot[oid], "shape": self._shape_code[o.shape],
                        "colour": self._colour_code[o.colour], "size": o.size, "x": x, "y": y,
                        "moved": o.moved, "held": o.held_by == "infant", "cued": o.cued,
                        "reachable": self.reachable(o),
                        "caregiver_looks": self.caregiver_gaze == oid})
        out.sort(key=lambda d: d["slot"])
        return out

    def describe(self, o: Obj) -> str:
        if o.held_by == "infant":
            return "in the baby's hands"
        if o.inside:
            return f"inside the {self.objects[o.inside].name}" + ("" if self.visible(o) else " (hidden)")
        if o.on:
            return f"on the {self.objects[o.on].name}"
        x, y = o.pos
        near = "within the baby's reach" if self.reachable(o) else "out of the baby's reach"
        return f"on the floor at ({x},{y}), {near}"

    def caregiver_view(self) -> list[dict]:
        return [{"id": oid, "name": o.name, "colour": o.colour, "where": self.describe(o),
                 "visible_to_baby": self.visible(o), "movable": o.movable}
                for oid, o in self.objects.items()]

    def snapshot(self) -> list[dict]:
        return [{"id": oid, "place": list(self.place_of(o)), "inside": o.inside, "on": o.on,
                 "held": o.held_by == "infant", "visible": self.visible(o)}
                for oid, o in self.objects.items()]
