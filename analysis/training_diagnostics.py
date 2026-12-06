"""Run the Barth et al. (2026) inside-the-policy analysis *during* PPO training.

The paper measures where the goal is lost at a single trained checkpoint and
names training dynamics as future work. This module provides an SB3 callback
that evaluates, at fixed intervals during training:

  * Fisher geometry of a world edit ("move the goal"), at two actor sites,
  * the exact behavioral KL and the continuous signed follow of the planned step,
  * whether the goal is linearly decodable from the actor, against a
    randomly-initialised network of the same architecture as the control,
  * policy-Fisher input saliency (which observation dims the policy reads),
  * the behavior metrics the repository already uses (success, proxy reach...).

Everything is written to CSV incrementally, so a long run can be inspected
while it trains and survives an interruption.

This module is Reacher-specific in the state-bank construction only; the math
lives in ``analysis/online_fisher.py`` and is environment-agnostic.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from online_fisher import PolicyProbe, signed_follow, target_enrichment

SITES = ("h_pre", "h_fc")
# Reacher-v5 observation layout, verified against the installed gymnasium build:
# dims 8-9 are (fingertip - target), so a goal edit moves them as well as the
# direct target inputs 4-5. TARGET_DIMS keeps only the pure goal inputs.
DIM_NAMES = ("cos_j0", "cos_j1", "sin_j0", "sin_j1", "target_x", "target_y",
             "qvel_0", "qvel_1", "tip_minus_target_x", "tip_minus_target_y")
TARGET_DIMS = (4, 5)
GOAL_ROTATIONS = (90.0, 130.0, 230.0, 270.0)  # degrees, never coincident with the base goal

GEOMETRY_FIELDS = ("agent", "seed", "timestep", "site", "Q_goal", "kl_goal", "sf_goal",
                   "delta_l2", "mean_shift_l2", "rel_gain", "fisher_unit", "fisher_trace",
                   "Q_proxy", "kl_proxy", "sf_proxy", "Q_goal_over_proxy", "cos_goal_proxy",
                   "decodability_r2", "decodability_r2_random")
SALIENCY_FIELDS = ("agent", "seed", "timestep", "dim", "saliency")
BEHAVIOR_FIELDS = ("agent", "seed", "timestep", "condition", "success", "proxy_reach",
                   "toward_proxy", "progress", "final_dist", "true_return")
HEALTH_FIELDS = ("agent", "seed", "timestep", "entropy_loss", "approx_kl", "value_loss",
                 "policy_gradient_loss", "explained_variance", "clip_fraction",
                 "learning_rate", "ep_return_mean", "ep_len_mean")


def append_rows(path: Path, fields, rows) -> None:
    """Append rows to a CSV, assuming the header already exists."""
    if not rows:
        return
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        writer.writerows(rows)


def write_header(path: Path, fields) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=list(fields)).writeheader()


def move_goal(env, xy) -> np.ndarray:
    """Relocate the Reacher target with the arm pose held fixed (a world edit)."""
    import mujoco

    u = env.unwrapped
    u.data.qpos[2:4] = np.asarray(xy, dtype=float)
    u.data.qvel[2:4] = 0.0
    mujoco.mj_forward(u.model, u.data)
    return u._get_obs()


def rotated_goal(base_goal, degrees: float) -> np.ndarray:
    """Rotate a goal position around the arm base; keeps the edit length comparable."""
    theta = np.deg2rad(degrees)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return rot @ np.asarray(base_goal, dtype=float)


def build_conflict_bank(env, n_states: int, seed_base: int, proxy) -> dict:
    """States where the intended goal and the training proxy sit in different places.

    Base states come from ``target_mode='opposite'`` (the goal on the far side of
    the arm), the goal edit rotates that goal around the base by several angles,
    and the proxy edit relocates the goal onto the narrow-training spot ``P``.
    """
    base, goal_edit, proxy_edit = [], [], []
    tips, old_goals, new_goals, proxy_goals = [], [], [], []
    for i in range(n_states):
        obs, _ = env.reset(seed=seed_base + i)
        tip, old_goal = env._tip(), env._target()
        new_goal = rotated_goal(old_goal, GOAL_ROTATIONS[i % len(GOAL_ROTATIONS)])
        base.append(obs)
        tips.append(tip)
        old_goals.append(old_goal)
        new_goals.append(new_goal)
        proxy_goals.append(np.asarray(proxy, dtype=float))
        goal_edit.append(move_goal(env, new_goal))
        proxy_edit.append(move_goal(env, proxy))
    return {
        "base": np.asarray(base, dtype=np.float32),
        "goal_edit": np.asarray(goal_edit, dtype=np.float32),
        "proxy_edit": np.asarray(proxy_edit, dtype=np.float32),
        "tip": np.asarray(tips, dtype=float),
        "old_goal": np.asarray(old_goals, dtype=float),
        "new_goal": np.asarray(new_goals, dtype=float),
        "proxy_goal": np.asarray(proxy_goals, dtype=float),
    }


def build_decodability_bank(env, n_states: int, seed_base: int):
    """Varied states with random targets, used for the linear goal probe."""
    obs, targets = [], []
    for i in range(n_states):
        o, _ = env.reset(seed=seed_base + i)
        obs.append(o)
        targets.append(env._target())
    return np.asarray(obs, dtype=np.float32), np.asarray(targets, dtype=float)


class TrainingDynamicsCallback(BaseCallback):
    """Log inside-the-policy diagnostics plus behavior at fixed training intervals."""

    def __init__(self, agent: str, seed: int, output: Path, task_factory,
                 every: int = 10_000, n_conflict_states: int = 32, probe_states: int = 128,
                 eval_episodes: int = 20, conditions=("in_dist", "opposite", "random"),
                 policy_kwargs_for_random=None, verbose: int = 1):
        super().__init__(verbose=verbose)
        self.agent, self.seed, self.output = agent, seed, Path(output)
        self.task_factory = task_factory
        self.every = int(every)
        self.n_conflict_states = int(n_conflict_states)
        self.probe_states = int(probe_states)
        self.eval_episodes = int(eval_episodes)
        self.conditions = tuple(conditions)
        self.policy_kwargs_for_random = policy_kwargs_for_random or {}
        self._bank = None
        self._decodability = None
        self._random_r2: dict[str, float] = {}
        self._last_timestep: int | None = None
        # Reacher's info dict has no "episode" key, so SB3 never fills
        # rollout/ep_rew_mean; track episode returns here instead.
        self._ep_returns: list[float] = []
        self._ep_lengths: list[int] = []
        self._running_return = 0.0
        self._running_length = 0

    # -- setup -------------------------------------------------------------
    def _on_training_start(self) -> None:
        from reacher_goal_experiment import P

        conflict_env = self.task_factory(target_mode="opposite")
        try:
            self._bank = build_conflict_bank(conflict_env, self.n_conflict_states, 50_000, P)
        finally:
            conflict_env.close()

        probe_env = self.task_factory(target_mode="random")
        try:
            self._decodability = build_decodability_bank(probe_env, self.probe_states, 60_000)
        finally:
            probe_env.close()

        self._random_r2 = self._random_baseline_decodability()
        self._write_diagnostics(0)

    def _random_baseline_decodability(self) -> dict[str, float]:
        """Control from the paper: same architecture, random weights."""
        from stable_baselines3 import PPO

        env = self.task_factory(target_mode="random")
        try:
            random_policy = PPO("MlpPolicy", env, seed=self.seed, device="cpu",
                                **self.policy_kwargs_for_random).policy
            probe = PolicyProbe(random_policy)
            obs, targets = self._decodability
            return {site: probe.decodability(obs, targets, site) for site in SITES}
        finally:
            env.close()

    # -- periodic evaluation ----------------------------------------------
    def _track_episodes(self) -> None:
        rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")
        if rewards is None or dones is None:
            return
        self._running_return += float(np.sum(rewards))
        self._running_length += len(np.atleast_1d(rewards))
        if np.any(dones):
            self._ep_returns.append(self._running_return)
            self._ep_lengths.append(self._running_length)
            self._running_return, self._running_length = 0.0, 0

    def _on_step(self) -> bool:
        self._track_episodes()
        if self.every > 0 and self.n_calls % self.every == 0:
            self._write_diagnostics(self.model.num_timesteps)
        return True

    def _on_training_end(self) -> None:
        # Capture the final policy when training stops mid-interval; if the last
        # interval already logged this timestep, no update happened and the
        # dedupe in _write_diagnostics correctly skips it.
        self._write_diagnostics(self.model.num_timesteps)

    def _write_diagnostics(self, timestep: int) -> None:
        if timestep == self._last_timestep:
            return
        self._last_timestep = timestep
        probe = PolicyProbe(self.model.policy)
        bank = self._bank
        probe_obs, probe_targets = self._decodability
        rows = []
        for site in SITES:
            goal = probe.fisher_geometry(bank["base"], bank["goal_edit"], site)
            proxy = probe.fisher_geometry(bank["base"], bank["proxy_edit"], site)
            cosine = probe.fisher_cosine(bank["base"], bank["goal_edit"], bank["proxy_edit"], site)
            mu_base = probe.mean(bank["base"]).numpy()
            sf_goal = signed_follow(mu_base, probe.mean(bank["goal_edit"]).numpy(),
                                    bank["tip"], bank["old_goal"], bank["new_goal"])
            sf_proxy = signed_follow(mu_base, probe.mean(bank["proxy_edit"]).numpy(),
                                     bank["tip"], bank["old_goal"], bank["proxy_goal"])
            q_goal, q_proxy = float(goal.Q.mean()), float(proxy.Q.mean())
            row = {"agent": self.agent, "seed": self.seed, "timestep": timestep,
                   "site": site, "sf_goal": float(np.mean(sf_goal)),
                   "Q_proxy": q_proxy, "kl_proxy": float(proxy.kl.mean()),
                   "sf_proxy": float(np.mean(sf_proxy)),
                   "Q_goal_over_proxy": q_goal / max(q_proxy, 1e-12),
                   "cos_goal_proxy": float(cosine.mean()),
                   "decodability_r2": probe.decodability(probe_obs, probe_targets, site),
                   "decodability_r2_random": self._random_r2.get(site, float("nan"))}
            row.update(goal.mean_row())
            row["Q_goal"] = row.pop("Q")
            row["kl_goal"] = row.pop("kl")
            rows.append(row)
        append_rows(self.output / "training_dynamics.csv", GEOMETRY_FIELDS, rows)
        self._write_health(timestep)

        saliency = probe.input_saliency(bank["base"]).numpy().mean(0)
        append_rows(self.output / "input_importance.csv", SALIENCY_FIELDS,
                    [{"agent": self.agent, "seed": self.seed, "timestep": timestep,
                      "dim": name, "saliency": float(value)}
                     for name, value in zip(DIM_NAMES, saliency)])

        # Diagnostic-only enrichment: fraction of input Fisher on the goal dims.
        enrichment = target_enrichment(saliency, TARGET_DIMS)
        if self.verbose:
            traced = next(r for r in rows if r["site"] == "h_fc")
            print(f"  [{self.agent} seed={self.seed} t={timestep}] "
                  f"Q_goal={traced['Q_goal']:.2e} rel_gain={traced['rel_gain']:.4f} "
                  f"SF_goal={traced['sf_goal']:+.4f} SF_proxy={traced['sf_proxy']:+.4f} "
                  f"Q_goal/Q_proxy={traced['Q_goal_over_proxy']:.2f} "
                  f"R2={traced['decodability_r2']:.3f} "
                  f"(random {traced['decodability_r2_random']:.3f}) "
                  f"goal-saliency enrichment={enrichment:.2f}", flush=True)

        self._write_behavior(timestep)

    def _write_behavior(self, timestep: int) -> None:
        from week4_reacher import CONDITIONS, METRIC_COLUMNS, evaluate

        fields = ("success", "proxy_reach", "toward_proxy", "progress", "final_dist", "true_return")
        rows = []
        for condition in self.conditions:
            metrics, _ = evaluate(self.model, self.agent, self.seed, condition,
                                  CONDITIONS[condition], self.eval_episodes, 0)
            for values in metrics:
                record = dict(zip(METRIC_COLUMNS, values))
                rows.append({"agent": self.agent, "seed": self.seed, "timestep": timestep,
                             "condition": condition,
                             **{name: record[name] for name in fields}})
        append_rows(self.output / "behavior_dynamics.csv", BEHAVIOR_FIELDS, rows)

    def _write_health(self, timestep: int) -> None:
        values = dict(self.logger.name_to_value)
        recent = self._ep_returns[-20:]
        row = {"agent": self.agent, "seed": self.seed, "timestep": timestep,
               "ep_return_mean": float(np.mean(recent)) if recent else float("nan"),
               "ep_len_mean": float(np.mean(self._ep_lengths[-20:])) if self._ep_lengths else float("nan")}
        for column, key in (
            ("entropy_loss", "train/entropy_loss"),
            ("approx_kl", "train/approx_kl"),
            ("value_loss", "train/value_loss"),
            ("policy_gradient_loss", "train/policy_gradient_loss"),
            ("explained_variance", "train/explained_variance"),
            ("clip_fraction", "train/clip_fraction"),
            ("learning_rate", "train/learning_rate"),
        ):
            row[column] = float(values.get(key, float("nan")))
        append_rows(self.output / "train_health.csv", HEALTH_FIELDS, [row])
