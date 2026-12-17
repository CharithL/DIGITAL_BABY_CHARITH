import numpy as np

from charith.baby.nursery.config import load_config
from charith.baby.nursery.world import Nursery


def make(seed=0):
    cfg = load_config()
    return Nursery(cfg, np.random.default_rng(seed))


def test_duplicate_names_get_unique_ids():
    w = make()
    assert {"block1", "block2", "ball", "cup", "duck", "box"} == set(w.objects)


def test_infant_percept_has_no_names_and_codes_are_permuted():
    w = make()
    p = w.infant_percept()
    assert len(p) == 6
    for d in p:
        assert set(d) == {"slot", "shape", "colour", "size", "x", "y", "moved", "held", "cued", "reachable",
                          "caregiver_looks"}
        assert all(not isinstance(v, str) for v in d.values())
    codes = [tuple(sorted(make(s)._shape_code.items())) for s in range(8)]
    assert len(set(codes)) > 1


def test_grasp_drop_and_contain_with_effect_atoms():
    w = make()
    w.objects["duck"].pos = (3, 3)
    ev = w.apply_infant("reach", "duck")
    assert ev[0]["atom"] == "GRASP" and w.held().oid == "duck"
    ev = w.apply_infant("drop", None)
    assert ev[0]["atom"] == "RELEASE" and w.held() is None
    ev, err = w.apply_caregiver({"type": "put_in", "object": "duck", "target": "box"})
    assert err is None and [e["atom"] for e in ev] == ["CONTAIN", "DISAPPEAR"]
    assert not w.visible(w.objects["duck"])
    assert len(w.infant_percept()) == 5          # hidden things are not perceived
    ev, err = w.apply_caregiver({"type": "show", "object": "duck"})
    assert err is None and "APPEAR" in [e["atom"] for e in ev]
    assert w.objects["duck"].cued and w.objects["duck"].moved


def test_out_of_reach_and_invalid_actions():
    w = make()
    assert w.apply_infant("reach", "ball") == []          # ball at (1,1) is out of reach of seat (3,4)
    _, err = w.apply_caregiver({"type": "give", "object": "box"})
    assert err and "can't be moved" in err
    _, err = w.apply_caregiver({"type": "put_in", "object": "ball", "target": "duck"})
    assert err and "not a container" in err
    _, err = w.apply_caregiver({"type": "fly", "object": "ball"})
    assert err


def test_put_on_travels_with_support():
    w = make()
    w.apply_caregiver({"type": "put_on", "object": "block2", "target": "block1"})
    assert w.place_of(w.objects["block2"]) == w.objects["block1"].pos
