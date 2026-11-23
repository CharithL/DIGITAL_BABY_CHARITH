"""Sweep inhibition (g_I, tau_I) on synthetic sheet input and classify each setting.

* early: broad and prolonged (active fraction > 0.5 and persistence > 0.5);
* late:  localised and transient (active fraction < 0.25 and persistence < 0.5);
* other: neither.

The synthetic drive is a localised Gaussian bump (amplitude 0.8, width 1 unit) on a 0.1 background,
at random positions. Pick the maturation schedule from the sweep; the equations do not guarantee
the switch. Writes a markdown table to stdout (and to --out).

    python scripts/stage0_ei_sweep.py --out docs/results/stage0_ei_sweep.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401  (threads + path)
from charith.baby.stage0.config import load_config
from charith.baby.stage0.learner.maturation import LateralDynamics, Maturation


def bumps(rows: int, cols: int, n: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.divmod(np.arange(rows * cols), cols)
    cy, cx = rng.uniform(0, rows - 1, n), rng.uniform(0, cols - 1, n)
    d2 = (yy[None] - cy[:, None]) ** 2 + (xx[None] - cx[:, None]) ** 2
    return 0.1 + 0.8 * np.exp(-d2 / 2.0)


def classify(reg: dict[str, np.ndarray]) -> str:
    af, pers = float(np.mean(reg["active_fraction"])), float(np.mean(reg["persistence"]))
    if af > 0.5 and pers > 0.5:
        return "early"
    if af < 0.25 and pers < 0.5:
        return "late"
    return "other"


def sweep(cfg, gain: float, g_values, tau_values, n: int = 64, seed: int = 0):
    rows, cols = (int(v) for v in cfg.p("body_map.sheet"))
    lat = LateralDynamics(rows, cols, cfg.p("lateral"))
    drive = bumps(rows, cols, n, np.random.default_rng(seed))
    table = {}
    for g in g_values:
        for tau in tau_values:
            reg = lat.regime(lat.settle(drive, gain, g, tau))
            table[(g, tau)] = (classify(reg), float(np.mean(reg["active_fraction"])),
                               float(np.mean(reg["persistence"])), float(np.mean(reg["latency"])))
    return table


def schedule_endpoints(cfg) -> dict[str, tuple]:
    mat = Maturation(cfg)
    rows, cols = (int(v) for v in cfg.p("body_map.sheet"))
    lat = LateralDynamics(rows, cols, cfg.p("lateral"))
    drive = bumps(rows, cols, 64, np.random.default_rng(1))
    out = {}
    for name, m in (("m=0", 0.0), ("m=1", 1.0)):
        g = mat._lerp(mat.g_I, m)
        tau = mat._lerp(mat.tau_I, m)
        gain = mat._lerp(mat.gain_range, m)
        reg = lat.regime(lat.settle(drive, gain, g, tau))
        out[name] = (classify(reg), g, tau, gain, float(np.mean(reg["active_fraction"])),
                     float(np.mean(reg["persistence"])), float(np.mean(reg["latency"])))
    return out


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    cfg = load_config()
    mat = Maturation(cfg)
    g_values = [0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
    tau_values = [1.0, 2.0, 4.0, 8.0, 16.0]
    lines = ["# E/I sweep (synthetic sheet input)", "",
             "Cell: regime (active fraction / persistence / latency in settling steps).", ""]
    for label, gain in (("immature gain", mat.gain_range[0]), ("mature gain", mat.gain_range[1])):
        table = sweep(cfg, gain, g_values, tau_values)
        lines += [f"## {label} = {gain}", "", "| g_I \\ tau_I | " + " | ".join(str(t) for t in tau_values) + " |",
                  "|---|" + "---|" * len(tau_values)]
        for g in g_values:
            cells = [f"{r} ({a:.2f}/{p:.2f}/{l:.1f})" for r, a, p, l in (table[(g, t)] for t in tau_values)]
            lines.append(f"| {g} | " + " | ".join(cells) + " |")
        lines.append("")
    ends = schedule_endpoints(cfg)
    lines += ["## Chosen schedule endpoints", "", "| | regime | g_I | tau_I | gain | active fraction | persistence | latency |",
              "|---|---|---|---|---|---|---|---|"]
    for name, (r, g, tau, gain, a, p, l) in ends.items():
        lines.append(f"| {name} | {r} | {g} | {tau} | {gain} | {a:.2f} | {p:.2f} | {l:.1f} |")
    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return text


if __name__ == "__main__":
    main()
