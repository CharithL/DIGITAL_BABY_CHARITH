"""Attribution of each sensation: self, external-or-unexplained, or uncertain.

From motor evidence E (action model vs. twin log-likelihood) and the action model's
standardised residual R:

    p_self        = sig((E - tau_E) / s_E) * sig((tau_R - R) / s_R)
    p_unexplained = sig((R - tau_R) / s_R) * (1 - sig((E - tau_E) / s_E))
    p_uncertain   = 1 - p_self - p_unexplained        (clipped at 0)

A large residual means *unexplained*, not automatically external. The thresholds are operational:
fitted on calibration seeds by the evaluator, stored with the run, never fed back into learning.
"""
from __future__ import annotations

import math

from ..config import Stage0Config


def _sig(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


class Attribution:
    def __init__(self, cfg: Stage0Config):
        P = cfg.p("attribution")
        self.tau_E, self.s_E = float(P["tau_E"]), float(P["s_E"])
        self.tau_R, self.s_R = float(P["tau_R"]), float(P["s_R"])

    def __call__(self, E: float, R: float) -> tuple[float, float, float]:
        if not (math.isfinite(E) and math.isfinite(R)):
            return float("nan"), float("nan"), float("nan")
        se = _sig((E - self.tau_E) / self.s_E)
        sr = _sig((self.tau_R - R) / self.s_R)
        p_self = se * sr
        p_unexplained = (1.0 - sr) * (1.0 - se)
        return p_self, p_unexplained, max(0.0, 1.0 - p_self - p_unexplained)


class OrientingReadout:
    """Rooting-like readout in the wake-like state: g * cheek_touch * (1 - attenuation * p_self).

    The reflex parameters are the same for self and external touch; only p_self differs. The
    cheek mask is innate brainstem wiring of the body, used here and by no learner.
    """

    def __init__(self, cfg: Stage0Config, cheek_mask):
        P = cfg.p("orienting")
        self.gain = float(P["gain"])
        self.attenuation = float(P["attenuation"])
        self.cheek = cheek_mask

    def __call__(self, touch, p_self: float, state: str) -> float:
        if state != "wake_like" or self.cheek is None or not self.cheek.any():
            return 0.0
        cheek_touch = float(touch[self.cheek].max())
        att = self.attenuation * p_self if math.isfinite(p_self) else 0.0
        return self.gain * cheek_touch * (1.0 - att)
