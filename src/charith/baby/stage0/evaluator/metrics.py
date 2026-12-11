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


def session_events(rec: dict[str, np.ndarray], window: int = 3) -> dict[str, np.ndarray]:
    """Onset indices of self-generated and externally imposed events in an intervention session.

    * self contact: a new wall/self contact with no intervention active;
    * external touch: a new externally imposed contact during a pure external-touch intervention;
    * mixed: a new external contact during an own movement (labelled as mixed by the world);
    * own movement: a motor command starts after a still step, no intervention active;
    * passive movement: the first step of a passive displacement;
    * delayed feedback: a new wall/self contact during a delayed-feedback window (self-made, late);
    * omitted contact: an own movement starting while a patch of the wall is removed;
    * drift contact: a new wall contact with no motor command in the last ``window`` steps (the
      drifting womb wall made it, not the body); reported, never counted as self.

    A self contact needs a motor command in the last ``window`` steps, as the S4 self-generated
    onsets do (change log 30)."""
    label = rec["label"]
    none = label == ""
    started = np.r_[True, label[1:] != label[:-1]]
    moving = rec["moving"].astype(bool)
    move_onset = moving & np.r_[True, ~moving[:-1]]
    moved = moving.copy()
    for k in range(1, window):
        moved[k:] |= moving[:-k]
    onset_self = rec["onset_self"].astype(bool)
    return {
        "self_contact": np.flatnonzero(onset_self & none & moved),
        "drift_contact": np.flatnonzero(onset_self & none & ~moved),
        "external_touch": np.flatnonzero(rec["onset_ext"] & (label == "external_touch")),
        "mixed": np.flatnonzero(rec["onset_ext"] & (label == "external_touch_during_movement")),
        "own_movement": np.flatnonzero(move_onset & none),
        "passive_movement": np.flatnonzero(started & (label == "passive_displacement")),
        "delayed_feedback": np.flatnonzero(rec["onset_self"] & (label == "delayed_feedback")),
        "omitted_contact": np.flatnonzero(move_onset & (label == "omitted_contact")),
    }


SELF_EVENTS = ("self_contact", "own_movement")
EXTERNAL_EVENTS = ("external_touch", "passive_movement")
PER_TYPE = ("passive_movement", "delayed_feedback", "omitted_contact", "external_touch", "mixed")


def balanced(a: np.ndarray, b: np.ndarray, rng: np.random.Generator | None) -> tuple[np.ndarray, np.ndarray]:
    """Equal numbers of the two event classes (the larger one subsampled without replacement)."""
    if rng is None:
        return a, b
    n = min(a.size, b.size)
    pick = lambda x: x[np.sort(rng.choice(x.size, size=n, replace=False))] if x.size > n else x
    return pick(a), pick(b)


def attribution_metrics(rec: dict[str, np.ndarray], window: int = 3,
                        rng: np.random.Generator | None = None) -> dict:
    """Motor-evidence AUCs (self vs. external, overall and per intervention type), calibration of
    p_self on class-balanced events (base rate stated), and the orienting readout.

    With ``rng`` the self and external event pools are subsampled to equal size (review
    section 4), so the expected calibration error is measured at a 50% base rate."""
    ev = session_events(rec)
    E, p = rec["E"].astype(float), rec["p_self"].astype(float)
    score = {k: window_max(E, idx, window) for k, idx in ev.items()}
    pself = {k: window_max(p, idx, window) for k, idx in ev.items()}
    keep = lambda a: a[np.isfinite(a)]
    self_E = np.r_[tuple(score[k] for k in SELF_EVENTS)]
    self_p = np.r_[tuple(pself[k] for k in SELF_EVENTS)]
    ext_E = np.r_[tuple(score[k] for k in EXTERNAL_EVENTS)]
    ext_p = np.r_[tuple(pself[k] for k in EXTERNAL_EVENTS)]
    i_self, i_ext = balanced(np.arange(self_E.size), np.arange(ext_E.size), rng)
    out = {
        "n_events": {k: int(v.size) for k, v in ev.items()},
        "n_balanced": int(min(i_self.size, i_ext.size)) if rng is not None else None,
        "auc_all": roc_auc(keep(self_E[i_self]), keep(ext_E[i_ext])),
        "auc_touch": roc_auc(keep(score["self_contact"]), keep(score["external_touch"])),
        "auc_movement": roc_auc(keep(score["own_movement"]), keep(score["passive_movement"])),
        "auc_mixed_vs_external": roc_auc(keep(score["mixed"]), keep(score["external_touch"])),
        "auc_by_type": {k: roc_auc(keep(self_E), keep(score[k])) for k in PER_TYPE},
        "auc_self_vs_drift_contact": roc_auc(keep(self_E), keep(score["drift_contact"])),
        "mean_E": {k: float(np.nanmean(v)) if v.size else float("nan") for k, v in score.items()},
        "mean_p_self": {k: float(np.nanmean(v)) if v.size else float("nan") for k, v in pself.items()},
    }
    ps = np.r_[self_p[i_self], ext_p[i_ext]]
    y = np.r_[np.ones(i_self.size), np.zeros(i_ext.size)]
    ok = np.isfinite(ps)
    out["ece_p_self"] = expected_calibration_error(ps[ok], y[ok])
    out["ece_base_rate"] = float(y[ok].mean()) if ok.any() else float("nan")
    ps_all = np.r_[self_p, ext_p]
    y_all = np.r_[np.ones(self_p.size), np.zeros(ext_p.size)]
    ok_all = np.isfinite(ps_all)
    out["ece_p_self_unbalanced"] = expected_calibration_error(ps_all[ok_all], y_all[ok_all])
    out["unbalanced_base_rate"] = float(y_all[ok_all].mean()) if ok_all.any() else float("nan")
    for name in ("self_touch", "ext_touch"):                 # realised match of external to self-touch
        if f"n_{name}" in rec:
            on = rec[f"n_{name}"] > 0
            out[f"{name}_patch"] = float(rec[f"n_{name}"][on].mean()) if on.any() else float("nan")
            out[f"{name}_pressure"] = float(rec[f"p_{name}"][on].mean()) if on.any() else float("nan")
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


def fit_attribution_thresholds_balanced(E_self: np.ndarray, E_ext: np.ndarray, R_quiet: np.ndarray,
                                        R_self: np.ndarray, R_ext: np.ndarray,
                                        rng: np.random.Generator) -> dict[str, float]:
    """Operational thresholds without the likelihood refit (review section 4).

    The likelihood fit learned the sessions' 73% self share and put tau_E at -43.6, calling an
    event "self" even when the twin predicted it better, which contradicts the definition. Here:

    * the self and external calibration events are first subsampled to equal numbers;
    * tau_R and s_R come from the residual on quiet steps, as before (95th percentile; a third
      of the 50-95% spread);
    * tau_E is Youden's optimal cut of the motor evidence, never below 0: "self" requires the
      action model to predict better than the twin;
    * s_E (only the slope) minimises the expected calibration error of p_self on those
      balanced calibration events."""
    ok_s, ok_e = np.isfinite(E_self), np.isfinite(E_ext)
    Es, Ee = E_self[ok_s], E_ext[ok_e]
    Rs, Re = R_self[ok_s], R_ext[ok_e]
    i_s, i_e = balanced(np.arange(Es.size), np.arange(Ee.size), rng)
    Es, Ee, Rs, Re = Es[i_s], Ee[i_e], Rs[i_s], Re[i_e]
    R = R_quiet[np.isfinite(R_quiet)]
    tau_R = float(np.percentile(R, 95))
    s_R = max((tau_R - float(np.percentile(R, 50))) / 3.0, 0.05)
    E = np.r_[Es, Ee]
    y = np.r_[np.ones(Es.size), np.zeros(Ee.size)]
    cuts = np.unique(E)
    j = np.array([np.mean(Es >= c) - np.mean(Ee >= c) for c in cuts]) if cuts.size else np.zeros(1)
    youden_cut = float(cuts[int(np.argmax(j))]) if cuts.size else 0.0
    tau_E = max(0.0, youden_cut)
    Rev = np.where(np.isfinite(np.r_[Rs, Re]), np.r_[Rs, Re], tau_R)
    r_fac = _sig((tau_R - Rev) / s_R)
    best = (np.inf, 1.0)
    for s_E in np.geomspace(0.05, 100.0, 60):
        p = _sig((E - tau_E) / s_E) * r_fac
        ece = expected_calibration_error(p, y)
        if ece < best[0]:
            best = (ece, float(s_E))
    return {"tau_E": tau_E, "s_E": best[1], "tau_R": tau_R, "s_R": s_R, "youden_cut": youden_cut,
            "youden_J": float(j.max()) if j.size else 0.0, "ece_calibration": float(best[0]),
            "n_events_per_class": int(Es.size)}


def beats_control(values: list[float], controls: list[float], min_wins: int = 4) -> dict:
    """Pass rule (Appendix B): beats its control in >= min_wins of the paired seeds, and on the mean."""
    v, c = np.asarray(values, float), np.asarray(controls, float)
    wins = int(np.sum(v > c))
    return {"wins": wins, "n": int(v.size), "mean": float(v.mean()), "control_mean": float(c.mean()),
            "pass": bool(wins >= min_wins and v.mean() > c.mean())}
