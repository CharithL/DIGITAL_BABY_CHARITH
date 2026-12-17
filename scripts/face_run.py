"""Play with CHARITH in a browser, or watch an existing nursery caregiver."""
from __future__ import annotations

import argparse
import datetime as dt
import threading
import time
from pathlib import Path

import _bootstrap  # noqa: F401  (threads + path)
from charith.baby.face.config import CAREGIVERS, face_config, nursery_config
from charith.baby.face.mind import new_mind, save_mind
from charith.baby.language.checkpoint import check_perception, load_mind, perception_of
from charith.baby.nursery.world import Nursery
import numpy as np
from charith.baby.face.server import FaceServer, FaceSession
from charith.baby.nursery.session import git_state, run_session


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", help="YAML overrides for configs/face/default.yaml")
    ap.add_argument("--caregiver", choices=CAREGIVERS)
    ap.add_argument("--host", help="explicitly change the local bind address")
    ap.add_argument("--port", type=int)
    ap.add_argument("--no-learn", action="store_true")
    ap.add_argument("--fresh-mind", action="store_true", help="ignore the previous checkpoint")
    ap.add_argument("--from-mind", type=Path,
                    help="start from this saved brain (e.g. one rebuilt from Stage B runs); it is only "
                         "read, never written: play continues in the face's own mind_file")
    ap.add_argument("--nursery-config")
    ap.add_argument("--seed", type=int, default=int(time.time()))
    ap.add_argument("--out", type=Path, help="session log directory")
    args = ap.parse_args(argv)
    overrides = {k: v for k, v in vars(args).items()
                 if k in ("caregiver", "host", "port", "nursery_config") and v is not None}
    if args.no_learn:
        overrides["learn"] = False
    face = face_config(args.config, overrides)
    cfg = nursery_config(face)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = args.out or Path("runs/face") / stamp
    path = Path(face["mind_file"])
    code_seed = face["code_seed"]
    mind, sessions, parent, meta = None, [], None, {}
    if face["learn"]:
        if args.from_mind:
            if path.exists() and path.resolve() == args.from_mind.resolve():
                raise SystemExit("--from-mind must not be the face's own mind_file")
            mind, meta = load_mind(args.from_mind, code_seed)
            sessions, parent = meta["sessions"], str(args.from_mind)
            if path.exists():  # keep the face's earlier brain; never lose learning
                kept = path.with_name(f"{path.stem}.before_{stamp}{path.suffix}")
                path.replace(kept)
                print(f"Earlier face brain kept as {kept}", flush=True)
        elif not args.fresh_mind and path.exists():
            mind, meta = load_mind(path, code_seed)
            sessions, parent = meta["sessions"], meta.get("parent")
        else:
            if path.exists():  # --fresh-mind: keep the old brain rather than overwrite it
                kept = path.with_name(f"{path.stem}.before_{stamp}{path.suffix}")
                path.replace(kept)
                print(f"Earlier face brain kept as {kept}", flush=True)
            mind = new_mind()
        check_perception(meta, Nursery(cfg, np.random.default_rng(0)))
        print(f"CHARITH's brain: {len(sessions)} earlier sessions, {mind.words.n_events} word bindings",
              flush=True)
    session = FaceSession(cfg, face, mind)
    commit = git_state()["git_commit"]

    this = {"run": str(out), "seed": args.seed, "caregiver": face["caregiver"], "via": "face"}

    def checkpoint() -> None:
        if mind is not None:
            save_mind(path, mind, code_seed, commit, sessions=[*sessions, {**this,
                      "bindings_after": int(mind.words.n_events)}], parent=parent,
                      perception=perception_of(Nursery(cfg, np.random.default_rng(0))))

    def on_step(rec: dict) -> None:
        session.on_step(rec)
        if rec["t"] % 100 == 0:
            checkpoint()

    errors = []

    def run() -> None:
        try:
            run_session(cfg, args.seed, out, learners=[mind] if mind else [],
                        caregiver=session.human, on_step=on_step, stop=session.stop)
            checkpoint()
        except Exception as exc:
            errors.append(exc)
        finally:
            session.finish(success=not errors)

    # Closing the window or a kill must not lose what CHARITH learned since the last checkpoint:
    # SIGTERM (and SIGBREAK on Windows) stop the session the same way Ctrl+C does.
    import signal
    for sig in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, sig):
            signal.signal(getattr(signal, sig), lambda *_: session.control({"kind": "stop"}))

    with FaceServer((face["host"], face["port"]), session) as server:
        host = "localhost" if face["host"] == "127.0.0.1" else face["host"]
        print(f"Open http://{host}:{server.server_port} in Chrome or Edge", flush=True)
        worker = threading.Thread(target=run, name="nursery")
        worker.start()
        # A short accept timeout keeps Ctrl+C responsive on Windows too.
        server.timeout = 0.2
        try:
            while worker.is_alive():
                server.handle_request()
        except KeyboardInterrupt:
            session.control({"kind": "stop"})
        finally:
            worker.join()
    if errors:
        raise errors[0]
    print(f"Session log: {out}")


if __name__ == "__main__":
    main()
