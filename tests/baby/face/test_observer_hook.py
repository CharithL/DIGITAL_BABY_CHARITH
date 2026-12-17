import threading

from charith.baby.nursery.config import load_config
from charith.baby.nursery.report import load_steps
from charith.baby.nursery.session import run_session


def test_observer_changes_nothing(tmp_path):
    cfg = load_config(overrides={"steps": 40})
    plain, observed = tmp_path / "plain", tmp_path / "observed"
    seen = []
    baseline = run_session(cfg, 22, plain, on_step=None)
    summary = run_session(cfg, 22, observed, on_step=seen.append)
    assert summary == baseline
    for file in ("steps.jsonl", "summary.json"):
        assert (plain / file).read_bytes() == (observed / file).read_bytes()
    assert seen == load_steps(plain)
    assert len(seen) == cfg["steps"]


def test_stop_before_first_turn():
    stop = threading.Event()
    stop.set()
    assert run_session(load_config(), 1, stop=stop)["turns"] == 0
