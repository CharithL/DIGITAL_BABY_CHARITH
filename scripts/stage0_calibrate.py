"""Fit operational attribution thresholds on calibration-seed intervention sessions.

Reads ``session.npz`` from every calibration run folder under --runs, fits tau_E, s_E, tau_R, s_R
and writes a YAML overrides file used by held-out runs. The thresholds shape only behavioural
readouts; they never reach learning.

``--method balanced`` (default; review section 4): equal numbers of self and external events,
tau_E = Youden's cut but never below 0, s_E minimising calibration error
(``fit_attribution_thresholds_balanced``). ``--method likelihood`` is the dropped refit, kept to
reproduce the baseline (tau_E = -43.6).

    python scripts/stage0_calibrate.py --runs runs/cal_s5 --out configs/stage0/calibrated.yaml
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import yaml

import _bootstrap  # noqa: F401  (threads + path)
from charith.baby.stage0.config import load_conditions
from charith.baby.stage0.evaluator.metrics import (fit_attribution_thresholds, fit_attribution_thresholds_balanced,
                                                   session_events, window_max)


def load_session(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", required=True, help="folder holding calibration run folders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--method", choices=("balanced", "likelihood"), default="balanced")
    ap.add_argument("--seed", type=int, default=0, help="rng seed of the balanced subsampling")
    args = ap.parse_args(argv)
    cal = set(load_conditions().calibration_seeds)
    E_self, E_ext, R_quiet, R_self, R_ext, used = [], [], [], [], [], []
    for run_dir in sorted(Path(args.runs).iterdir()):
        sess = run_dir / "session.npz"
        meta = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))["meta"] if sess.exists() else None
        if meta is None or int(meta["seed"]) not in cal:
            continue
        rec = load_session(sess)
        rec["onset_self"], rec["onset_ext"] = rec["onset_self"].astype(bool), rec["onset_ext"].astype(bool)
        ev = session_events(rec)
        E = rec["E"].astype(float)
        R = rec["R"].astype(float)
        idx_self = np.r_[ev["self_contact"], ev["own_movement"]]
        idx_ext = np.r_[ev["external_touch"], ev["passive_movement"]]
        E_self.append(window_max(E, idx_self, args.window))
        E_ext.append(window_max(E, idx_ext, args.window))
        R_self.append(R[idx_self])
        R_ext.append(R[idx_ext])
        quiet = (rec["label"] == "") & ~rec["onset_self"] & ~rec["moving"].astype(bool)
        R_quiet.append(rec["R"].astype(float)[quiet])
        used.append(f"{run_dir.name} (seed {meta['seed']})")
    if not used:
        raise SystemExit("no calibration sessions found")
    args_fit = (np.concatenate(E_self), np.concatenate(E_ext), np.concatenate(R_quiet),
                np.concatenate(R_self), np.concatenate(R_ext))
    if args.method == "balanced":
        fit = fit_attribution_thresholds_balanced(*args_fit, np.random.default_rng(args.seed))
    else:
        fit = fit_attribution_thresholds(*args_fit)
    doc = {"params": {"attribution": {k: float(fit[k]) for k in ("tau_E", "s_E", "tau_R", "s_R")}}}
    header = (f"# Attribution thresholds fitted {date.today().isoformat()} on calibration seeds only "
              f"(method: {args.method}).\n"
              f"# Sessions: {', '.join(used)}\n"
              f"# Youden J on calibration events: {fit['youden_J']:.3f}\n")
    Path(args.out).write_text(header + yaml.safe_dump(doc, sort_keys=True), encoding="utf-8")
    print(header + json.dumps(fit, indent=1))
    return fit


if __name__ == "__main__":
    main()
