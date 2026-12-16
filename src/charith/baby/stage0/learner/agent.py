"""Stage0Agent: wires CHARITH's body-side parts and learners together.

Inside ``observe`` the raw sensory vector reaches the body map before attribution runs, and
attribution never attenuates what the maps learn from. ``frozen()`` stops all learning and
restores the complete state afterwards, so probes leave every weight bit-identical.

Body map (review section 2): with ``body_map_input: split`` a touch map (48 channels) and a
position map (16 channels) learn side by side; with ``joint`` one map learns on all 64. Touch
learning is gated by centred touch activity (``body_map.touch_gate``). With ``touch_protomap``
an early active-sleep phase of spontaneous skin waves runs before movement starts
(``wave_phase``); the complete state at its end is kept as the waves-only baseline.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
import yaml

from ..agent.clock import make_clock
from ..agent.frontends import BodySense, ModalityNorm
from ..agent.motor import make_motor
from ..agent.spontaneous import SkinWaves
from ..config import Stage0Config
from ..seeds import SeedTree
from ..state import flatten, unflatten
from ..types import (N_PROPRIO, N_SENSE, N_TOUCH, STATES, AgentOutputs, MotorCommand, Observation,
                     ReflexWiring)
from .attribution import Attribution, OrientingReadout
from .body_map import BodyMap, SheetLearner, make_map
from .maturation import LateralDynamics, Maturation
from .modulator import Modulator
from .predictor import ForwardModel

NAN = float("nan")


class Stage0Agent:
    def __init__(self, cfg: Stage0Config, seeds: SeedTree, wiring: ReflexWiring | None = None):
        self.cfg = cfg
        self.seeds = seeds
        self.wiring = wiring
        self.clock = make_clock(cfg, seeds.child("clock"))
        self.motor = make_motor(cfg, seeds.subtree("motor"), self.clock)
        self.maturation = Maturation(cfg)
        self.modulator = Modulator(cfg)
        self.sense = BodySense(cfg)
        # Revision 2: with the realistic schedule the touch map has its own normaliser, fed by the
        # touch pathway (receptor output and skin waves); the forward model keeps the receptors'.
        self.realistic = cfg.schedule == "realistic"
        self.ladder = cfg.exposure != "legacy"
        self.waves_only = cfg.waves_only
        if self.realistic:
            Ps = cfg.p("body_sense")
            self.touch_norm = ModalityNorm(N_TOUCH, Ps["norm_tau"], Ps["var_floor"]["touch"])
        else:
            self.touch_norm = self.sense.touch          # one normaliser, as in revision 1
        self.hour = 0.0
        self.wave_active = False
        self.split = cfg.body_map_input == "split"
        self.body_map = None          # the map the S3 probe tests: touch map (split) or joint map
        self.position_map = None
        self.body_sheet = None
        self.position_sheet = None
        if cfg.body_map:
            rows, cols = (int(v) for v in cfg.p("body_map.sheet"))
            lateral = (LateralDynamics(rows, cols, cfg.p("lateral")) if cfg.lateral_dynamics else None)
            kappa = float(cfg.p("lateral.drive_kappa"))
            if self.split:
                self.body_map = make_map(cfg, N_TOUCH, seeds.child("body_map"))
                self.position_map = make_map(cfg, N_PROPRIO, seeds.child("position_map"))
                self.position_sheet = SheetLearner(self.position_map, self.maturation, "touch", lateral, kappa)
            else:
                self.body_map = BodyMap(cfg, seeds.child("body_map"))
            self.body_sheet = SheetLearner(self.body_map, self.maturation, "touch", lateral, kappa)
        self.touch_gate = float(cfg.p("body_map.touch_gate"))
        self.onset_learning = bool(cfg.onset_learning)
        self._touch_on = np.zeros(N_TOUCH, bool)       # onset_learning: channels past the gate last step
        self.touch_dims = np.arange(N_SENSE) < N_TOUCH
        n_units = self.body_map.n if self.body_map is not None else 0
        self.touch_wins = np.zeros(n_units, np.int64)      # winners on gated (touch) learning steps
        self.touch_steps = 0
        self.skin_waves = None
        if (cfg.touch_protomap and self.body_map is not None and wiring is not None
                and wiring.skin_positions is not None):
            self.skin_waves = SkinWaves(wiring.skin_positions, cfg.p("protomap"), seeds.child("protomap"))
        if self.realistic and self.skin_waves is not None:
            self.wave_fade = tuple(float(w) for w in cfg.p("skin_waves.fade_weeks"))
        self.wave_steps = 0
        self.wave_state: dict[str, Any] | None = None      # complete state at the end of the wave phase
        self.predictor = ForwardModel(cfg, seeds.child("predictor")) if cfg.forward_model else None
        self.attribution = Attribution(cfg) if (cfg.attribution and cfg.forward_model) else None
        self.orienting = OrientingReadout(cfg, wiring.cheek if wiring is not None else None)
        self.p_self = self.p_unexplained = self.p_uncertain = NAN
        self.orient = 0.0
        self.efference = np.zeros(8, np.float32)
        self.state, self.age = STATES[0], 0.0
        self.surprise = 0.0
        self.motor_evidence = NAN
        self.residual = NAN
        self.errors: dict[str, float] = {}
        self.obs_index = -1
        self.n_observed = 0
        self.last_z = np.zeros(N_SENSE)
        self.bm_activity = np.zeros(n_units)
        self.bm_winner = -1
        self.pm_activity = np.zeros(self.position_map.n if self.position_map is not None else 0)
        self.pm_winner = -1
        self._frozen = False

    # the body maps ------------------------------------------------------------------------
    def touch_active(self, touch: np.ndarray) -> bool:
        """The touch gate: some input is more than ``touch_gate`` from the touch map's running mean."""
        return bool(np.max(np.abs(np.asarray(touch, float) - self.touch_norm.mean)) > self.touch_gate)

    def wave_rate(self, age: float) -> float:
        """Skin-wave rate in active sleep (realistic schedule): 1 at 24 weeks, 0 from 35 weeks."""
        g = 24.0 + 16.0 * age
        g0, g1 = self.wave_fade
        return max(0.0, 1.0 - (g - g0) / (g1 - g0))

    def touch_pathway_input(self, touch: np.ndarray) -> np.ndarray:
        """What reaches the touch map (realistic schedule): the receptor output, with skin waves
        (active sleep only, fading with age) entering centrally as max(receptor output, wave);
        with ``waves_only`` the waves alone."""
        wave = None
        self.wave_active = False
        if self.skin_waves is not None and self.state == STATES[0]:
            rate = self.wave_rate(self.age)
            if rate > 0.0:
                wave = self.skin_waves.step(rate)
                self.wave_active = bool(wave.any())
        if self.waves_only:
            return wave if wave is not None else np.zeros(N_TOUCH)
        if wave is None:
            return np.asarray(touch, float)
        return np.maximum(touch, wave)

    def _map_step(self, z: np.ndarray, M: float, age: float, gate: bool, learn: bool,
                  with_proprio: bool = True) -> None:
        x = z * self.sense.scale
        if self.split:
            self.bm_winner, self.bm_activity = self.body_sheet.step(x[:N_TOUCH], M, age, learn=learn and gate)
            if with_proprio:
                self.pm_winner, self.pm_activity = self.position_sheet.step(x[N_TOUCH:], M, age, learn=learn)
        else:
            if with_proprio:
                dims = None if gate else ~self.touch_dims     # position weights learn on every step
            else:
                dims = self.touch_dims                        # wave phase: no position input exists
            self.bm_winner, self.bm_activity = self.body_sheet.step(
                x, M, age, learn=learn and (gate or with_proprio), dims=dims)
        if learn and gate:
            self.touch_wins[self.bm_winner] += 1
            self.touch_steps += 1

    def wave_phase(self) -> int:
        """Early active sleep before movement: spontaneous skin waves drive the touch pathway.

        Only the touch normaliser and the touch map (or the touch weights of the joint map) learn;
        there is no movement, no position input and no prediction. Returns the number of steps."""
        if self.skin_waves is None or self.wave_steps or self.realistic:
            return 0                                     # the realistic schedule has no pre-phase
        n = int(self.cfg.p("protomap.steps"))
        M = self.modulator.gain(STATES[0], 0.0)
        clip = self.sense.clip
        no_proprio = np.zeros(N_PROPRIO)
        for _ in range(n):
            touch = self.skin_waves.step()
            gate = self.touch_active(touch)
            zt = np.clip(self.sense.touch.transform(touch), -clip, clip)
            self.sense.touch.update(touch)
            self._map_step(np.concatenate([zt, no_proprio]), M, 0.0, gate, learn=True, with_proprio=False)
        self.wave_steps = n
        self.wave_state = copy.deepcopy(self.state_dict())
        return n

    # the step ---------------------------------------------------------------------------
    def act(self, state: str, age: float) -> MotorCommand:
        self.state, self.age = state, age
        if self.ladder:
            self.hour = self.clock.hour(self.clock.t_last)
        if self.realistic:
            self.efference = self.motor.step(state, age, self.hour)
        else:
            self.efference = self.motor.step(state, age)
        return MotorCommand(self.efference)

    def begin_segment(self, t0: int, age: float, hour: float) -> None:
        """A new exposure segment: age and hour jump; the state, the movement phase and short-term
        context are redrawn; every learner and normaliser continues unchanged."""
        self.clock.begin_segment(t0, age, hour)
        self.motor.begin_segment(age, hour)
        if self.predictor is not None:
            self.predictor.reset_context()
        if self.realistic and self.skin_waves is not None:
            self.skin_waves.origin, self.skin_waves.wait = -1, self.skin_waves._gap()
        self.age, self.hour = float(age), float(hour) % 24.0

    def cache_predictions(self, cmd: MotorCommand) -> None:
        """Predictions of the coming sensations, made before the outcome exists."""
        if self.predictor is not None:
            self.predictor.cache(cmd.torque, self.obs_index)

    def observe(self, obs: Observation) -> None:
        if not isinstance(obs, Observation):
            raise TypeError("Stage0Agent.observe accepts only an Observation")
        self.obs_index += 1
        z = self.sense.transform(obs.touch, obs.proprio)
        if self.realistic:
            touch_in = self.touch_pathway_input(obs.touch)
            gate = self.touch_active(touch_in)
            zt = np.clip(self.touch_norm.transform(touch_in), -self.sense.clip, self.sense.clip)
            if self.onset_learning:            # entry 58: learn only where a touch has just begun
                on = np.abs(np.asarray(touch_in, float) - self.touch_norm.mean) > self.touch_gate
                onset = on & ~self._touch_on
                if not self._frozen:
                    self._touch_on = on
                gate = bool(onset.any())
                if gate:
                    zt = np.where(onset, zt, 0.0)
            z_map = np.concatenate([zt, z[N_TOUCH:]])
            if not self._frozen:
                self.sense.update(obs.touch, obs.proprio)
                self.touch_norm.update(touch_in)
        else:
            gate = self.touch_active(obs.touch)
            z_map = z
            if not self._frozen:
                self.sense.update(obs.touch, obs.proprio)
        self.last_z = z
        if self.body_map is not None:
            M = self.modulator.gain(self.state, self.surprise)
            self._map_step(z_map, M, self.age, gate, learn=not self._frozen)
        if self.predictor is not None:
            out = self.predictor.observe(z, self.obs_index, learn=not self._frozen)
            if "motor_evidence" in out:
                self.motor_evidence = float(out["motor_evidence"])
                self.residual = float(out["residual"])
                self.surprise = max(0.0, self.residual - 1.0)   # gates the next map update
                ea, et = out["err_action"][1], out["err_twin"][1]
                # np.add.reduce(x) / n is np.mean(x), bit for bit, without the wrapper
                errors = {"err_action": float(np.add.reduce(ea ** 2) / N_SENSE),
                          "err_twin": float(np.add.reduce(et ** 2) / N_SENSE),
                          "err_action_touch": float(np.add.reduce(ea[:48] ** 2) / 48),
                          "err_twin_touch": float(np.add.reduce(et[:48] ** 2) / 48)}
                for d, ea_d in out["err_action"].items():          # per modality and horizon (S4 report)
                    et_d = out["err_twin"].get(d)
                    if et_d is None:
                        continue
                    for mod, sl, n in (("touch", slice(0, N_TOUCH), N_TOUCH), ("proprio", slice(N_TOUCH, N_SENSE), N_PROPRIO)):
                        errors[f"err_action_{mod}_h{d}"] = float(np.add.reduce(ea_d[sl] ** 2) / n)
                        errors[f"err_twin_{mod}_h{d}"] = float(np.add.reduce(et_d[sl] ** 2) / n)
                self.errors = errors
        # attribution comes last and only shapes a behavioural readout, never the maps' input
        if self.attribution is not None:
            self.p_self, self.p_unexplained, self.p_uncertain = self.attribution(self.motor_evidence, self.residual)
        self.orient = self.orienting(obs.touch, self.p_self, self.state)
        if not self._frozen:
            self.n_observed += 1

    def replay_own_sequences(self) -> None:
        pass

    def outputs(self) -> AgentOutputs:
        extras = {"torque_l1": float(np.abs(self.efference).sum()), "twitch_onsets": self.motor.last_onsets,
                  "bm_winner": self.bm_winner, **self.errors}
        if self.ladder:
            extras.update(self.motor.extras())
            extras["hour"] = self.hour
            extras["wave_active"] = self.wave_active
        return AgentOutputs(p_self=self.p_self, p_unexplained=self.p_unexplained, p_uncertain=self.p_uncertain,
                            body_map_activity=self.bm_activity.astype(np.float32), state=self.state,
                            age=self.age, surprise=self.surprise, motor_evidence=self.motor_evidence,
                            residual=self.residual, orient=self.orient, extras=extras)

    # read-only access for probes ----------------------------------------------------------
    def body_map_distances(self, touch: np.ndarray, proprio: np.ndarray | None = None,
                           touch_only: bool = False) -> np.ndarray:
        """Squared distances (n, units) of touch patterns (n, 48) to the probed map's units.

        Split: the touch map (posture plays no part). Joint: posture ``proprio`` (16,), or held at
        its running mean when None; ``touch_only`` scores the touch weights alone."""
        T = np.atleast_2d(np.asarray(touch, float))
        P = self.sense.proprio.mean if proprio is None else np.asarray(proprio, float)
        Z = self.sense.transform_batch(T, P)
        if self.realistic:                                 # the touch map's own normaliser
            tn = self.touch_norm
            Z[:, :N_TOUCH] = np.clip((T - tn.mean) / np.sqrt(max(tn.pooled_var(), tn.floor)),
                                     -self.sense.clip, self.sense.clip)
        Z = Z * self.sense.scale
        if self.split:
            return self.body_map.distances_batch(Z[:, :N_TOUCH])
        if touch_only:
            X, W = Z[:, :N_TOUCH], self.body_map.w[:, :N_TOUCH]
            return np.sum(X ** 2, axis=1)[:, None] + np.sum(W ** 2, axis=1)[None, :] - 2.0 * X @ W.T
        return self.body_map.distances_batch(Z)

    def body_map_settling(self, touch: np.ndarray, proprio: np.ndarray | None = None,
                          age: float | None = None) -> np.ndarray | None:
        """Settling traces (S, n, units) of touch patterns at this (or a given) age; None without E/I."""
        if self.body_sheet is None or self.body_sheet.lateral is None:
            return None
        return self.body_sheet.settled(self.body_map_distances(touch, proprio), self.age if age is None else age)

    # freezing and state -------------------------------------------------------------------
    @contextmanager
    def frozen(self) -> Iterator["Stage0Agent"]:
        snapshot = copy.deepcopy(self.state_dict())
        previous, self._frozen = self._frozen, True
        try:
            yield self
        finally:
            self.load_state_dict(snapshot)
            self._frozen = previous

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def state_dict(self) -> dict[str, Any]:
        s: dict[str, Any] = {
            "clock": self.clock.state_dict(), "motor": self.motor.state_dict(),
            "sense": self.sense.state_dict(),
            "agent": {"state": self.state, "age": self.age, "surprise": self.surprise,
                      "efference": self.efference.copy(), "n_observed": self.n_observed,
                      "last_z": self.last_z.copy(), "bm_activity": self.bm_activity.copy(),
                      "bm_winner": self.bm_winner, "pm_activity": self.pm_activity.copy(),
                      "pm_winner": self.pm_winner, "obs_index": self.obs_index,
                      "motor_evidence": self.motor_evidence, "residual": self.residual,
                      "errors": dict(self.errors), "p": [self.p_self, self.p_unexplained, self.p_uncertain],
                      "orient": self.orient, "touch_wins": self.touch_wins.copy(),
                      "touch_steps": self.touch_steps, "wave_steps": self.wave_steps},
        }
        if self.body_map is not None:
            s["body_map"] = self.body_map.state_dict()
        if self.position_map is not None:
            s["position_map"] = self.position_map.state_dict()
        if self.skin_waves is not None:
            s["skin_waves"] = self.skin_waves.state_dict()
        if self.predictor is not None:
            s["predictor"] = self.predictor.state_dict()
        if self.realistic:
            s["touch_norm"] = self.touch_norm.state_dict()
        if self.ladder:
            s["agent"]["hour"] = self.hour
            s["agent"]["wave_active"] = self.wave_active
        return s

    def load_state_dict(self, s: Mapping[str, Any]) -> None:
        self.clock.load_state_dict(s["clock"])
        self.motor.load_state_dict(s["motor"])
        self.sense.load_state_dict(s["sense"])
        a = s["agent"]
        self.state, self.age = str(a["state"]), float(a["age"])
        self.surprise = float(a["surprise"])
        self.efference = np.array(a["efference"], np.float32)
        self.n_observed = int(a["n_observed"])
        self.last_z = np.array(a["last_z"], float)
        self.bm_activity = np.array(a["bm_activity"], float)
        self.bm_winner = int(a["bm_winner"])
        self.pm_activity = np.array(a["pm_activity"], float)
        self.pm_winner = int(a["pm_winner"])
        self.obs_index = int(a["obs_index"])
        self.motor_evidence = float(a["motor_evidence"])
        self.residual = float(a["residual"])
        self.errors = {k: float(v) for k, v in dict(a["errors"]).items()}
        self.p_self, self.p_unexplained, self.p_uncertain = (float(v) for v in a["p"])
        self.orient = float(a["orient"])
        self.touch_wins = np.array(a["touch_wins"], np.int64)
        self.touch_steps = int(a["touch_steps"])
        self.wave_steps = int(a["wave_steps"])
        if self.body_map is not None:
            self.body_map.load_state_dict(s["body_map"])
        if self.position_map is not None:
            self.position_map.load_state_dict(s["position_map"])
        if self.skin_waves is not None:
            self.skin_waves.load_state_dict(s["skin_waves"])
        if self.predictor is not None:
            self.predictor.load_state_dict(s["predictor"])
        if self.realistic:
            self.touch_norm.load_state_dict(s["touch_norm"])
        if self.ladder:
            self.hour = float(a["hour"])
            self.wave_active = bool(a["wave_active"])

    def save(self, path: str | Path) -> None:
        from ..log import save_npz
        arrays = {f"state/{k}": v for k, v in flatten(self.state_dict()).items()}
        arrays["meta/config"] = np.array(self.cfg.to_yaml())
        arrays["meta/seed_root"] = np.array(self.seeds.root)
        arrays["meta/seed_names"] = np.array("/".join(self.seeds._names))
        if self.wiring is not None:
            arrays["meta/wiring_cheek"] = self.wiring.cheek
            if self.wiring.skin_positions is not None:
                arrays["meta/wiring_skin_positions"] = self.wiring.skin_positions
        save_npz(path, arrays)

    @classmethod
    def load(cls, path: str | Path) -> "Stage0Agent":
        from ..config import from_dict
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        cfg = from_dict(yaml.safe_load(str(arrays["meta/config"])))
        seeds = SeedTree(int(arrays["meta/seed_root"]))
        for name in filter(None, str(arrays["meta/seed_names"]).split("/")):
            seeds = seeds.subtree(name)
        wiring = None
        if "meta/wiring_cheek" in arrays:
            pos = arrays.get("meta/wiring_skin_positions")
            wiring = ReflexWiring(arrays["meta/wiring_cheek"].astype(bool),
                                  None if pos is None else np.array(pos, float))
        agent = cls(cfg, seeds, wiring=wiring)
        agent.load_state_dict(unflatten({k[len("state/"):]: v for k, v in arrays.items()
                                         if k.startswith("state/")}))
        return agent
