"""Evaluator: logs per-step outputs and truth summaries, runs probes; never trains anything."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..config import Stage0Config
from ..log import RunLog
from ..seeds import SeedTree
from ..log import save_npz
from ..types import REGIONS, STATE_CODE, STATES, AgentOutputs, Truth
from .anticipation import Anticipation
from .interventions import run_session
from .metrics import attribution_metrics
from .probes import body_map_probe, maturation_probe, runwide_stimulus, twitch_probe
from .schedule import ScheduleStats
from .truth import ContactStats


class ForwardModelStats:
    """Action model vs. twin errors per modality and horizon (review section 3).

    Groups of steps: all; contact onsets with no external touch or intervention (``onset``, the
    S4 definition so far); *self-generated* contact onsets, which also need a motor command in the
    last ``window`` steps (the drifting womb wall makes onsets of its own); and the remaining
    drift-only onsets. The S4 bar is the touch-only gain at self-generated onsets, horizon 1;
    the proprio gain is reported separately. Gain = (twin error - action error) / twin error."""

    def __init__(self, window: int = 3) -> None:
        self.groups = ("all", "onset", "self_onset", "drift_onset")
        self.sums = {g: {} for g in self.groups}
        self.counts = {g: {} for g in self.groups}
        self.recent: list[bool] = []
        self.window = int(window)

    def update(self, out: AgentOutputs, truth: Truth, stats: dict[str, int]) -> None:
        torque = (truth.extra or {}).get("torque")
        self.recent = (self.recent + [bool(torque is not None and np.any(np.asarray(torque) != 0))])[-self.window:]
        keys = [k for k in out.extras if k.startswith("err_")]
        if not keys:
            return
        onset = stats["n_onsets"] > 0 and stats["n_ext"] == 0 and truth.intervention is None
        moved = any(self.recent)
        for g, flag in (("all", True), ("onset", onset), ("self_onset", onset and moved),
                        ("drift_onset", onset and not moved)):
            if flag:
                for k in keys:
                    self.sums[g][k] = self.sums[g].get(k, 0.0) + float(out.extras[k])
                    self.counts[g][k] = self.counts[g].get(k, 0) + 1

    def mean(self, group: str, key: str) -> float:
        n = self.counts[group].get(key, 0)
        return self.sums[group][key] / n if n else float("nan")

    def summary(self) -> dict[str, Any]:
        if not self.counts["all"]:
            return {}
        res: dict[str, Any] = {}
        for g in self.groups:
            for k in sorted(self.sums[g]):
                res[f"{g}_{k}"] = self.mean(g, k)
        n = {g: self.counts[g].get("err_action", 0) for g in self.groups}
        res["n_self_contact_onsets"] = n["onset"]
        res["n_self_generated_onsets"] = n["self_onset"]
        res["n_drift_onsets"] = n["drift_onset"]
        gains: dict[str, float] = {}
        for g in ("all", "self_onset", "drift_onset"):
            for key in self.sums[g]:
                if key.startswith("err_twin_") and key.count("_h"):
                    a, t = self.mean(g, key.replace("err_twin_", "err_action_")), self.mean(g, key)
                    gains[f"{g}_{key[len('err_twin_'):]}"] = (t - a) / t if t > 0 else float("nan")
        res["gain"] = gains
        res["action_beats_twin_on_self_contacts"] = bool(n["onset"] and self.mean("onset", "err_action") < self.mean("onset", "err_twin"))
        res["action_beats_twin_on_self_contacts_touch"] = bool(
            n["onset"] and self.mean("onset", "err_action_touch") < self.mean("onset", "err_twin_touch"))
        res["s4_touch_gain_self_onsets_h1"] = gains.get("self_onset_touch_h1", float("nan"))
        res["s4_proprio_gain_self_onsets_h1"] = gains.get("self_onset_proprio_h1", float("nan"))
        res["s4_touch_passes"] = bool(np.isfinite(res["s4_touch_gain_self_onsets_h1"]) and res["s4_touch_gain_self_onsets_h1"] > 0)
        return res


class MotorStats:
    def __init__(self) -> None:
        self.steps = {s: 0 for s in STATES}
        self.budget = {s: 0.0 for s in STATES}
        self.twitch_onsets = {s: 0 for s in STATES}

    def update(self, out: AgentOutputs) -> None:
        s = out.state
        self.steps[s] += 1
        self.budget[s] += float(out.extras.get("torque_l1", 0.0))
        self.twitch_onsets[s] += int(out.extras.get("twitch_onsets", 0))

    def summary(self, dt_s: float) -> dict[str, Any]:
        total = max(sum(self.steps.values()), 1)
        return {
            "state_share": {s: self.steps[s] / total for s in STATES},
            "torque_budget_per_step": {s: self.budget[s] / max(self.steps[s], 1) for s in STATES},
            "twitch_rate_per_s": {s: self.twitch_onsets[s] / max(self.steps[s], 1) / dt_s for s in STATES},
        }


class Evaluator:
    def __init__(self, cfg: Stage0Config, seeds: SeedTree, log: RunLog):
        self.cfg = cfg
        self.log_ = log
        self.rng = seeds.child("evaluator")
        self.probe_every = int(cfg.p("probes.every"))
        self.contacts = ContactStats()
        self.motor = MotorStats()
        self.fm = ForwardModelStats()
        self._last_state: str | None = None
        self.probe_results: list[dict[str, Any]] = []
        self.agent = None
        # revision 2, exposure ladder only (legacy runs keep their metrics byte for byte)
        self.ladder = cfg.exposure != "legacy"
        self.logging = True
        self.segment = None
        if self.ladder:
            self.receptor_contacts = ContactStats()          # what the receptors send (adaptation)
            day = tuple(cfg.p("maternal.day_hours"))
            self.schedule = ScheduleStats(cfg.p("anticipation.age_bins"), day,
                                          float(cfg.p("womb_clock.switch_week")), cfg.dt_ms / 1000.0)
            self.anticipation = Anticipation(cfg.p("anticipation"))
            self.log_receptors = bool(cfg.p("log.receptor_output"))   # 48 channels per logged step

    def start(self, agent, world, truth: Truth) -> None:
        self.agent = agent
        self.contacts.update(truth)

    def begin_segment(self, seg, world) -> None:
        self.segment = seg
        self.logging = seg.logged
        self.schedule.begin_segment(24.0 + 16.0 * seg.age, world.env.cramp)
        self.anticipation.begin_segment(seg.t0)
        self.contacts.begin_segment()                      # no episode, onset or change spans a jump
        self.receptor_contacts.begin_segment()
        self.log_.event(seg.t0, "segment", index=seg.index, age=seg.age, hour=seg.hour, week=seg.week,
                        logged=seg.logged)

    def before_step(self, t: int, agent, world) -> None:
        pass

    @staticmethod
    def receptor_truth(truth: Truth) -> Truth:
        """Truth seen through the receptors: active where the receptor output is above threshold."""
        ro = np.asarray(truth.extra["receptor_output"])
        src = np.where(ro > 0, np.maximum(truth.contact_source, 1), 0)
        return Truth(truth.receptor_region, src, intervention=truth.intervention,
                     extra={"pressure": ro, "torque": truth.extra["torque"]})

    def log(self, t: int, out: AgentOutputs, truth: Truth) -> None:
        if out.state != self._last_state:
            self.log_.event(t, "state", state=out.state, previous=self._last_state)
            self._last_state = out.state
        self.motor.update(out)
        record = {"state": STATE_CODE[out.state], "age": out.age,
                  "torque_l1": float(out.extras.get("torque_l1", 0.0)),
                  "p_self": out.p_self, "p_unexplained": out.p_unexplained,
                  "p_uncertain": out.p_uncertain, "motor_evidence": out.motor_evidence,
                  "residual": out.residual, "orient": out.orient}
        stats = self.contacts.update(truth)
        record.update(stats)
        self.fm.update(out, truth, stats)
        if self.ladder:
            rstats = self.receptor_contacts.update(self.receptor_truth(truth))
            self.schedule.update(out, truth)
            self.anticipation.update(t, truth, self.agent.predictor if self.agent is not None else None)
            if not self.logging:
                return
            ex, e = truth.extra, out.extras
            record.update({"segment": self.segment.index if self.segment else -1, "hour": float(ex["hour"]),
                           "moving": bool(np.any(np.asarray(ex["torque"]) != 0)),
                           "gm_active": bool(e.get("gm_active", False)), "twitch": int(e.get("twitch_onsets", 0)),
                           "breathing": bool(ex["breathing"]), "walking": bool(ex["walking"]),
                           "wave_active": bool(e.get("wave_active", False)), "hand_head": bool(ex["hand_head"]),
                           "n_receptor": rstats["n_contact"]})
            if self.log_receptors:                         # for change log 43's L(b)
                record["receptor_output"] = np.asarray(ex["receptor_output"], np.float32)
        self.log_.step(t, record)

    def probe_due(self, t: int) -> bool:
        return self.probe_every > 0 and t > 0 and (t + 1) % self.probe_every == 0

    def _body_map_probes(self, agent, world) -> dict[str, Any]:
        """S3 probes with touches matched to the run's own contact statistics; the joint map is
        also scored on its touch weights alone."""
        P = self.cfg.p("probes.body_map")
        if self.ladder:      # revision 2 (entry 38): run-wide stimulus primary, per-region alongside
            match = self.receptor_contacts.probe_match()
            wide = runwide_stimulus(match)
            out = {"body_map": body_map_probe(agent, world, self.rng, P, wide),
                   "body_map_per_region": body_map_probe(agent, world, self.rng, P, match)}
            if not agent.split:
                out["body_map_touch_only"] = body_map_probe(agent, world, self.rng, P, wide, touch_only=True)
            return out
        match = self.contacts.probe_match()
        out = {"body_map": body_map_probe(agent, world, self.rng, P, match)}
        if not agent.split:
            out["body_map_touch_only"] = body_map_probe(agent, world, self.rng, P, match, touch_only=True)
        return out

    @staticmethod
    def _touch_learning(agent) -> dict[str, Any]:
        wins, steps = agent.touch_wins, max(int(agent.touch_steps), 1)
        return {"touch_steps": int(agent.touch_steps), "n_units": int(wins.size),
                "units_winning": int(np.sum(wins > 0)), "units_winning_1pct": int(np.sum(wins >= 0.01 * steps))}

    def _probe_battery(self, t: int, agent, world) -> dict[str, Any]:
        result: dict[str, Any] = {"t": int(t), "age": float(agent.age)}
        if agent.body_map is not None:
            result.update(self._body_map_probes(agent, world))
            if agent.body_sheet.lateral is not None:
                result["maturation"] = maturation_probe(agent, world, self.rng, self.cfg.p("probes.body_map"))
            result["twitch"] = twitch_probe(agent, world, self.cfg.p("probes.twitch"))
            result["touch_learning"] = self._touch_learning(agent)
        return result

    def _wave_phase_probes(self, agent, world) -> dict[str, Any]:
        """The waves-only map (state at the end of the wave phase), probed with the same stimuli."""
        if agent.wave_state is None:
            return {}
        with agent.frozen():
            agent.load_state_dict(agent.wave_state)
            out = self._body_map_probes(agent, world)
            out["touch_learning"] = self._touch_learning(agent)
        return out

    def run_probes(self, t: int, agent, world) -> None:
        result = self._probe_battery(t, agent, world)
        self.probe_results.append(result)
        bm = result.get("body_map", {})
        self.log_.event(t, "probe", name="battery", age=result["age"],
                        single_part_fraction=bm.get("single_part_fraction"),
                        null_p95=bm.get("null_p95"))

    def finish(self, agent, world) -> dict[str, Any]:
        with agent.frozen():
            final = self._probe_battery(self.cfg.total_steps, agent, world)
        wave = self._wave_phase_probes(agent, world)
        if wave:
            final["wave_phase"] = wave
        self.log_.event(self.cfg.total_steps, "probe", name="final")
        if agent.body_map is not None:   # enough to recompute any body-map probe offline
            sense = agent.sense.state_dict()
            maps = {
                "body_map_w": agent.body_map.w, "touch_mean": sense["touch"]["mean"],
                "touch_var": sense["touch"]["var"], "proprio_mean": sense["proprio"]["mean"],
                "proprio_var": sense["proprio"]["var"], "receptor_region": world.receptor_region,
                "receptor_positions": world.receptor_positions(), "probe_proprio": world.current_proprio(),
                "touch_wins": agent.touch_wins}
            if agent.position_map is not None:
                maps["position_map_w"] = agent.position_map.w
            if agent.wave_state is not None:
                maps["wave_body_map_w"] = agent.wave_state["body_map"]["w"]
                maps["wave_touch_mean"] = agent.wave_state["sense"]["touch"]["mean"]
                maps["wave_touch_var"] = agent.wave_state["sense"]["touch"]["var"]
            if agent.realistic:                          # the touch map's own normaliser
                maps["touch_map_mean"] = agent.touch_norm.mean
                maps["touch_map_var"] = agent.touch_norm.var
            save_npz(self.log_.dir / "final_maps.npz", maps)
        metrics: dict[str, Any] = {
            "steps": self.cfg.total_steps, "environment": self.cfg.environment,
            "contacts": self.contacts.summary(), "motor": self.motor.summary(self.cfg.dt_ms / 1000.0),
            "forward_model": self.fm.summary(), "final": final, "probes": self.probe_results}
        if self.ladder:
            (phys, phys_cut), (rec, rec_cut) = self.contacts.episode_lengths(), self.receptor_contacts.episode_lengths()
            eps = np.concatenate(phys)
            metrics["exposure"] = {"rung": self.cfg.exposure, "steps": self.cfg.total_steps,
                                   "physical_episode_p99_steps": float(np.percentile(eps, 99)) if eps.size else float("nan")}
            # every episode length and its censoring flag, so step 4 can pool calibration runs (entry 39's L)
            arrays = {}
            for name, lengths, cut in (("physical", phys, phys_cut), ("receptor", rec, rec_cut)):
                for r, e, c in zip(REGIONS, lengths, cut):
                    arrays[f"{name}_{r}"], arrays[f"{name}_{r}_censored"] = e, c
            save_npz(self.log_.dir / "contact_episodes.npz", arrays)
            metrics["receptor_contacts"] = self.receptor_contacts.summary()
            metrics["schedule"] = self.schedule.summary(getattr(agent.clock, "episodes", None),
                                                        60.0 / (self.cfg.dt_ms / 1000.0))
            metrics["anticipation"] = self.anticipation.summary()
        P = self.cfg.p("interventions")
        if agent.predictor is not None and int(P["session_steps"]) > 0:
            match = self.contacts.self_touch_match()          # external touch matched to self-touch
            rec = run_session(agent, world, self.rng, P, match)
            save_npz(self.log_.dir / "session.npz", {k: (v.astype(str) if v.dtype.kind in "OU" else v)
                                                      for k, v in rec.items()})
            metrics["attribution"] = attribution_metrics(rec, rng=self.rng)   # balanced self/external
            metrics["attribution"]["self_touch_match"] = match
            self.log_.event(self.cfg.total_steps, "intervention_session", steps=len(rec["E"]),
                            labels=sorted(set(rec["label"].tolist()) - {""}))
        return metrics
