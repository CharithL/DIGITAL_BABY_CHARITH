"""State trees survive flatten -> npz -> unflatten."""
import numpy as np

from charith.baby.stage0.log import save_npz
from charith.baby.stage0.state import flatten, unflatten


def test_round_trip_through_npz(tmp_path):
    tree = {"a": np.arange(3.0), "b": {"c": 2, "d": "active_sleep", "e": None},
            "queue": [[np.array(5), np.ones(2), np.zeros(2)], [np.array(6), np.ones(2), np.ones(2)]],
            "empty": [], "hist": [np.zeros(2), np.ones(2)]}
    save_npz(tmp_path / "s.npz", flatten(tree))
    with np.load(tmp_path / "s.npz") as z:
        back = unflatten({k: z[k] for k in z.files})
    assert np.array_equal(back["a"], tree["a"])
    assert int(back["b"]["c"]) == 2 and str(back["b"]["d"]) == "active_sleep" and back["b"]["e"] is None
    assert len(back["queue"]) == 2 and int(back["queue"][1][0]) == 6
    assert np.array_equal(back["queue"][1][2], np.ones(2))
    assert len(back["empty"]) == 0
    assert isinstance(back["hist"], list) and np.array_equal(back["hist"][1], np.ones(2))
