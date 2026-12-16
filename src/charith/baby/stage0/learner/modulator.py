"""Three-factor gate: M_t = state_gain[state] * (1 + kappa * surprise_t)."""
from __future__ import annotations

from ..config import Stage0Config


class Modulator:
    def __init__(self, cfg: Stage0Config):
        P = cfg.p("modulator")
        self.three_factor = cfg.three_factor
        self.state_gain = {k: float(v) for k, v in P["state_gain"].items()}
        self.kappa = float(P["kappa"]) if cfg.surprise_modulation else 0.0
        self.cap = float(P["surprise_cap"])

    def gain(self, state: str, surprise: float = 0.0) -> float:
        if not self.three_factor:
            return 1.0
        return self.state_gain[state] * (1.0 + self.kappa * min(max(surprise, 0.0), self.cap))
