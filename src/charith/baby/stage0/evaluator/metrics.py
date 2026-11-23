"""Metric definitions (guide Appendix B). Pure functions; never train anything."""
from __future__ import annotations

import numpy as np


def selectivity(resp: np.ndarray, labels: np.ndarray, n_regions: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """SI_j = (r_max - r_rest) / (r_max + r_rest) per unit, and each unit's preferred region.

    ``resp`` is (stimuli, units); r_max is the mean response to the best region, r_rest the mean
    of the other regions' mean responses.
    """
    means = np.stack([resp[labels == r].mean(axis=0) for r in range(n_regions)])
    pref = means.argmax(axis=0)
    r_max = means.max(axis=0)
    r_rest = (means.sum(axis=0) - r_max) / (n_regions - 1)
    return (r_max - r_rest) / np.maximum(r_max + r_rest, 1e-12), pref


def single_part_fraction(si: np.ndarray, threshold: float = 0.5) -> float:
    return float(np.mean(si > threshold))


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUC: P(score(pos) > score(neg)), ties counted half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    sorted_v = allv[order]
    i = 0
    while i < len(sorted_v):
        j = i
        while j + 1 < len(sorted_v) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    r_pos = ranks[: pos.size].sum()
    return float((r_pos - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


def expected_calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    if p.size == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def window_max(x: np.ndarray, idx: np.ndarray, width: int) -> np.ndarray:
    """max of x over [i, i + width) for each onset index i (NaNs ignored)."""
    out = []
    for i in idx:
        seg = x[i:i + width]
        seg = seg[np.isfinite(seg)]
        out.append(seg.max() if seg.size else np.nan)
    return np.array(out)


def session_events(rec: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Onset indices of self-generated and externally imposed events in an intervention session.

    * self contact: a new wall/self contact with no intervention active;
    * external touch: a new externally imposed contact during a pure external-touch intervention;
    * mixed: a new external contact during an own movement (labelled as mixed by the world);
    * own movement: a motor command starts after a still step, no intervention active;
    * passive movement: the first step of a passive displacement.
    """
    label = rec["label"]
    none = label == ""
    started = np.r_[True, label[1:] != label[:-1]]
    moving = rec["moving"].astype(bool)
    move_onset = moving & np.r_[True, ~moving[:-1]]
    return {
        "self_contact": np.flatnonzero(rec["onset_self"] & none),
        "external_touch": np.flatnonzero(rec["onset_ext"] & (label == "external_touch")),
        "mixed": np.flatnonzero(rec["onset_ext"] & (label == "external_touch_during_movement")),
        "own_movement": np.flatnonzero(move_onset & none),
        "passive_movement": np.flatnonzero(started & (label == "passive_displacement")),
    }


def attribution_metrics(rec: dict[str, np.ndarray], window: int = 3) -> dict:
    """Motor-evidence AUCs (self vs. external), calibration of p_self, and the orienting readout."""
    ev = session_events(rec)
    E, p = rec["E"].astype(float), rec["p_self"].astype(float)
    score = {k: window_max(E, idx, window) for k, idx in ev.items()}
    pself = {k: window_max(p, idx, window) for k, idx in ev.items()}
    self_all = np.r_[score["self_contact"], score["own_movement"]]
    ext_all = np.r_[score["external_touch"], score["passive_movement"]]
    keep = lambda a: a[np.isfinite(a)]
    out = {
        "n_events": {k: int(v.size) for k, v in ev.items()},
        "auc_all": roc_auc(keep(self_all), keep(ext_all)),
        "auc_touch": roc_auc(keep(score["self_contact"]), keep(score["external_touch"])),
        "auc_movement": roc_auc(keep(score["own_movement"]), keep(score["passive_movement"])),
        "auc_mixed_vs_external": roc_auc(keep(score["mixed"]), keep(score["external_touch"])),
        "mean_E": {k: float(np.nanmean(v)) if v.size else float("nan") for k, v in score.items()},
        "mean_p_self": {k: float(np.nanmean(v)) if v.size else float("nan") for k, v in pself.items()},
    }
    ps = np.r_[pself["self_contact"], pself["own_movement"], pself["external_touch"], pself["passive_movement"]]
    y = np.r_[np.ones(ev["self_contact"].size + ev["own_movement"].size),
              np.zeros(ev["external_touch"].size + ev["passive_movement"].size)]
    ok = np.isfinite(ps)
    out["ece_p_self"] = expected_calibration_error(ps[ok], y[ok])
    wake = rec["state"] == "wake_like"
    orient = rec["orient"].astype(float)
    self_cheek = wake & rec["cheek_self"] & ~rec["cheek_ext"]
    ext_cheek = wake & rec["cheek_ext"] & (rec["label"] == "external_touch") & ~rec["moving"].astype(bool)
    out["orient_self_cheek"] = float(orient[self_cheek].mean()) if self_cheek.any() else float("nan")
    out["orient_external_cheek"] = float(orient[ext_cheek].mean()) if ext_cheek.any() else float("nan")
    out["orient_difference"] = out["orient_external_cheek"] - out["orient_self_cheek"]
    out["n_cheek_steps"] = {"self": int(self_cheek.sum()), "external": int(ext_cheek.sum())}
    return out


def _sig(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def fit_attribution_thresholds(E_self: np.ndarray, E_ext: np.ndarray, R_quiet: np.ndarray,
                               R_self: np.ndarray | None = None, R_ext: np.ndarray | None = None) -> dict[str, float]:
    """Operational thresholds from calibration seeds (never fed back into learning).

    tau_R is the 95th percentile of the residual on quiet steps and s_R a third of its 50-95%
    spread. Given those, (tau_E, s_E) maximise the Bernoulli likelihood of the event labels under
    the full p_self formula (self = 1, external = 0), so p_self is calibrated, not only ranked.
    Youden's J of the motor evidence is reported for reference."""
    ok_s, ok_e = np.isfinite(E_self), np.isfinite(E_ext)
    R = R_quiet[np.isfinite(R_quiet)]
    tau_R = float(np.percentile(R, 95))
    s_R = max((tau_R - float(np.percentile(R, 50))) / 3.0, 0.05)
    E = np.r_[E_self[ok_s], E_ext[ok_e]]
    y = np.r_[np.ones(ok_s.sum()), np.zeros(ok_e.sum())]
    if R_self is not None and R_ext is not None:
        Rev = np.r_[R_self[ok_s], R_ext[ok_e]]
        Rev = np.where(np.isfinite(Rev), Rev, tau_R)
    else:
        Rev = np.full(E.size, float(np.percentile(R, 50)))
    r_fac = _sig((tau_R - Rev) / s_R)
    best = (-np.inf, 0.0, 1.0)
    for tau_E in np.percentile(E, np.arange(2, 99, 2)):
        for s_E in np.geomspace(0.05, 100.0, 40):
            p = np.clip(_sig((E - tau_E) / s_E) * r_fac, 1e-6, 1 - 1e-6)
            ll = float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
            if ll > best[0]:
                best = (ll, float(tau_E), float(s_E))
    j = max((np.mean(E_self[ok_s] >= c) - np.mean(E_ext[ok_e] >= c) for c in np.unique(E)), default=0.0)
    return {"tau_E": best[1], "s_E": best[2], "tau_R": tau_R, "s_R": s_R, "youden_J": float(j),
            "log_likelihood": best[0], "n_events": int(E.size)}


def beats_control(values: list[float], controls: list[float], min_wins: int = 4) -> dict:
    """Pass rule (Appendix B): beats its control in >= min_wins of the paired seeds, and on the mean."""
    v, c = np.asarray(values, float), np.asarray(controls, float)
    wins = int(np.sum(v > c))
    return {"wins": wins, "n": int(v.size), "mean": float(v.mean()), "control_mean": float(c.mean()),
            "pass": bool(wins >= min_wins and v.mean() > c.mean())}
