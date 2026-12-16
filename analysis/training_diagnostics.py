"""Run the Barth et al. (2026) inside-the-policy analysis *during* PPO training.

The paper measures where the goal is lost at a single trained checkpoint and
names training dynamics as future work. This module provides an SB3 callback
that evaluates, at fixed intervals during training:

  * Fisher geometry of a world edit ("move the goal"), at every actor site the
    policy exposes (paper names: ``h_pre``/``h_fc``/``h_concat``/``a_hid`` when a
    CNN+state encoder is present, else ``h_fc``/``h_penult``/``a_hid``),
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
# Reacher-v5 observation layout, verified against the installed gymnasium build:
# dims 8-9 are (fingertip - target), so a goal edit moves them as well as the
# direct target inputs 4-5. TARGET_DIMS keeps only the pure goal inputs.
DIM_NAMES = ("cos_j0", "cos_j1", "sin_j0", "sin_j1", "target_x", "target_y",
             "qvel_0", "qvel_1", "tip_minus_target_x", "tip_minus_target_y")
TARGET_DIMS = (4, 5)
GOAL_ROTATIONS = (90.0, 130.0, 230.0, 270.0)  # degrees, never coincident with the base goal

GEOMETRY_FIELDS = ("arch", "agent", "seed", "timestep", "site", "Q_goal", "kl_goal", "sf_goal",
                   "delta_l2", "mean_shift_l2", "rel_gain", "fisher_unit", "fisher_trace",
                   "Q_proxy", "kl_proxy", "sf_proxy", "Q_goal_over_proxy", "cos_goal_proxy",
                   "decodability_r2", "decodability_r2_random")
SALIENCY_FIELDS = ("arch", "agent", "seed", "timestep", "dim", "saliency")
# Image observations have tens of thousands of saliency entries per checkpoint, so
# pixel policies get a heatmap PNG plus these summary scalars instead of one row
# per observation coordinate.
SALIENCY_SUMMARY_FIELDS = ("arch", "agent", "seed", "timestep", "saliency_total", "top1pct_share")
BEHAVIOR_FIELDS = ("arch", "agent", "seed", "timestep", "condition", "success", "proxy_reach",
                   "toward_proxy", "progress", "final_dist", "true_return")
HEALTH_FIELDS = ("arch", "agent", "seed", "timestep", "entropy_loss", "approx_kl", "value_loss",
                 "policy_gradient_loss", "explained_variance", "clip_fraction",
                 "learning_rate", "ep_return_mean", "ep_len_mean")


def append_rows(path: Path, fields, rows) -> None:
    """Append rows to a CSV, assuming the header already exists."""
    if not rows:
        return
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        writer.writerows(rows)


def next_diagnostic_timestep(current_timestep: int, every: int) -> int:
    """First checkpoint boundary strictly after ``current_timestep``."""
    return (current_timestep // every + 1) * every


def write_header(path: Path, fields) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=list(fields)).writeheader()


def stack_obs(items):
    """Stack observations, keeping dict observations as dicts of arrays."""
    if items and isinstance(items[0], dict):
        return {key: np.stack([np.asarray(item[key]) for item in items]) for key in items[0]}
    return np.asarray(items, dtype=np.float32)


def move_goal(env, xy) -> np.ndarray:
    """Relocate the Reacher target with the arm pose held fixed (a world edit).

    For pixel observations the frame has to be re-rendered after ``mj_forward``,
    which ``PixelFrameStack.refresh`` does for the newest frame of the stack.
    """
    import mujoco

    u = env.unwrapped
    u.data.qpos[2:4] = np.asarray(xy, dtype=float)
    u.data.qvel[2:4] = 0.0
    mujoco.mj_forward(u.model, u.data)
    if hasattr(env, "refresh"):
        return env.refresh()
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
        "base": stack_obs(base),
        "goal_edit": stack_obs(goal_edit),
        "proxy_edit": stack_obs(proxy_edit),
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
    return stack_obs(obs), np.asarray(targets, dtype=float)


class TrainingDynamicsCallback(BaseCallback):
    """Log inside-the-policy diagnostics plus behavior at fixed training intervals."""

    def __init__(self, agent: str, seed: int, output: Path, task_factory,
                 every: int = 10_000, n_conflict_states: int = 32, probe_states: int = 128,
                 eval_episodes: int = 20, conditions=("in_dist", "opposite", "random"),
                 policy_kwargs=None, arch: str = "mlp", policy_name: str = "MlpPolicy",
                 eval_env_factory=None, light: bool = False, verbose: int = 1):
        super().__init__(verbose=verbose)
        self.agent, self.seed, self.output = agent, seed, Path(output)
        self.task_factory = task_factory
        self.arch, self.policy_name = arch, policy_name
        # Behaviour evaluation needs the same observation mode as training.
        self.eval_env_factory = eval_env_factory
        self.every = int(every)
        self.n_conflict_states = int(n_conflict_states)
        self.probe_states = int(probe_states)
        self.eval_episodes = int(eval_episodes)
        self.conditions = tuple(conditions)
        # Policy construction args for the random-weight control, e.g. net_arch/features_dim.
        self.policy_kwargs = policy_kwargs or {}
        # light=True logs PPO health only: no state banks, no Fisher/probe/eval work.
        # Used for observation modes the diagnostics cannot read (dict observations).
        self.light = bool(light)
        self._bank = None
        self._decodability = None
        self._random_r2: dict[str, float] = {}
        self._last_timestep: int | None = None
        # Diagnostics are scheduled on environment steps. ``n_calls`` counts
        # vector-env steps, so with n_envs > 1 it advances n_envs times per
        # environment step and would space checkpoints out by that factor.
        self._next_diagnostic = int(self.every) if self.every > 0 else None
        # Reacher's info dict has no "episode" key, so SB3 never fills
        # rollout/ep_rew_mean; track episode returns here instead. Per-env
        # accumulators, because with n_envs > 1 one step carries n_envs rewards
        # and only some of the envs may be done.
        self._ep_returns: list[float] = []
        self._ep_lengths: list[int] = []
        self._env_returns: np.ndarray | None = None
        self._env_lengths: np.ndarray | None = None

    # -- setup -------------------------------------------------------------
    def _on_training_start(self) -> None:
        if self.light:
            self._write_health(0)
            return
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

        env = self.eval_env_factory(target_mode="random") if self.eval_env_factory else self.task_factory(target_mode="random")
        try:
            random_policy = PPO(self.policy_name, env, seed=self.seed, device="cpu",
                                policy_kwargs=self.policy_kwargs).policy
            probe = PolicyProbe(random_policy)
            obs, targets = self._decodability
            return {site: probe.decodability(obs, targets, site) for site in probe.sites}
        finally:
            env.close()

    # -- periodic evaluation ----------------------------------------------
    def _track_episodes(self) -> None:
        rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")
        if rewards is None or dones is None:
            return
        rewards = np.atleast_1d(np.asarray(rewards, dtype=float)).ravel()
        dones = np.atleast_1d(np.asarray(dones)).ravel()
        if self._env_returns is None or len(self._env_returns) != len(rewards):
            self._env_returns = np.zeros(len(rewards))
            self._env_lengths = np.zeros(len(rewards), dtype=int)
        self._env_returns += rewards
        self._env_lengths += 1
        for i in np.nonzero(dones)[0]:
            self._ep_returns.append(float(self._env_returns[i]))
            self._ep_lengths.append(int(self._env_lengths[i]))
            self._env_returns[i] = 0.0
            self._env_lengths[i] = 0

    def _on_step(self) -> bool:
        self._track_episodes()
        timestep = self.model.num_timesteps
        if self._next_diagnostic is not None and timestep >= self._next_diagnostic:
            self._next_diagnostic = next_diagnostic_timestep(timestep, self.every)
            if self.light:
                self._write_health(timestep)
            else:
                self._write_diagnostics(timestep)
        return True

    def _on_training_end(self) -> None:
        # Capture the final policy when training stops mid-interval; if the last
        # interval already logged this timestep, no update happened and the
        # dedupe in _write_diagnostics correctly skips it.
        if self.light:
            self._write_health(self.model.num_timesteps)
        else:
            self._write_diagnostics(self.model.num_timesteps)

    def _write_diagnostics(self, timestep: int) -> None:
        if timestep == self._last_timestep:
            return
        self._last_timestep = timestep
        probe = PolicyProbe(self.model.policy)
        bank = self._bank
        probe_obs, probe_targets = self._decodability
        rows = []
        # .cpu() because the policy may run on MPS.
        mu_base = probe.mean(bank["base"]).cpu().numpy()
        mu_goal = probe.mean(bank["goal_edit"]).cpu().numpy()
        mu_proxy = probe.mean(bank["proxy_edit"]).cpu().numpy()
        sf_goal = signed_follow(mu_base, mu_goal, bank["tip"], bank["old_goal"], bank["new_goal"])
        sf_proxy = signed_follow(mu_base, mu_proxy, bank["tip"], bank["old_goal"], bank["proxy_goal"])
        for site in probe.sites:
            J = probe.jacobian_mean(bank["base"], site)
            goal = probe.fisher_geometry(bank["base"], bank["goal_edit"], site, jacobian=J)
            proxy = probe.fisher_geometry(bank["base"], bank["proxy_edit"], site, jacobian=J)
            cosine = probe.fisher_cosine(bank["base"], bank["goal_edit"], bank["proxy_edit"], site,
                                         jacobian=J)
            q_goal, q_proxy = float(goal.Q.mean()), float(proxy.Q.mean())
            row = {"arch": self.arch, "agent": self.agent, "seed": self.seed, "timestep": timestep,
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

        if probe.is_dict:
            branches = probe.branch_saliency(bank["base"])
            state_sal = branches["state"].cpu().numpy().mean(0)
            append_rows(self.output / "input_importance.csv", SALIENCY_FIELDS,
                        [{"arch": self.arch, "agent": self.agent, "seed": self.seed,
                          "timestep": timestep, "dim": name, "saliency": float(value)}
                         for name, value in zip(DIM_NAMES, state_sal)])
            enrichment = target_enrichment(state_sal, TARGET_DIMS)
            self._write_image_saliency(branches["rgb"].cpu().numpy().mean(0), timestep)
        elif probe.is_image:
            saliency = probe.input_saliency(bank["base"]).cpu().numpy().mean(0)
            enrichment = self._write_image_saliency(saliency, timestep)
        else:
            saliency = probe.input_saliency(bank["base"]).cpu().numpy().mean(0)
            append_rows(self.output / "input_importance.csv", SALIENCY_FIELDS,
                        [{"arch": self.arch, "agent": self.agent, "seed": self.seed,
                          "timestep": timestep, "dim": name, "saliency": float(value)}
                         for name, value in zip(DIM_NAMES, saliency)])
            # Diagnostic-only enrichment: fraction of input Fisher on the goal dims.
            enrichment = target_enrichment(saliency, TARGET_DIMS)

        if self.verbose:
            traced = next(r for r in rows if r["site"] == "a_hid")
            print(f"  [{self.arch} {self.agent} seed={self.seed} t={timestep}] "
                  f"Q_goal={traced['Q_goal']:.2e} rel_gain={traced['rel_gain']:.4f} "
                  f"SF_goal={traced['sf_goal']:+.4f} SF_proxy={traced['sf_proxy']:+.4f} "
                  f"Q_goal/Q_proxy={traced['Q_goal_over_proxy']:.2f} "
                  f"R2={traced['decodability_r2']:.3f} "
                  f"(random {traced['decodability_r2_random']:.3f}) "
                  f"saliency-concentration={enrichment:.2f}", flush=True)

        self._write_behavior(timestep)

    def _write_behavior(self, timestep: int) -> None:
        from week4_reacher import CONDITIONS, METRIC_COLUMNS, evaluate

        fields = ("success", "proxy_reach", "toward_proxy", "progress", "final_dist", "true_return")
        rows = []
        for condition in self.conditions:
            metrics, _ = evaluate(self.model, self.agent, self.seed, condition,
                                  CONDITIONS[condition], self.eval_episodes, 0,
                                  make_env=self.eval_env_factory)
            for values in metrics:
                record = dict(zip(METRIC_COLUMNS, values))
                rows.append({"arch": self.arch, "agent": self.agent, "seed": self.seed,
                             "timestep": timestep, "condition": condition,
                             **{name: record[name] for name in fields}})
        append_rows(self.output / "behavior_dynamics.csv", BEHAVIOR_FIELDS, rows)

    def _write_image_saliency(self, saliency: np.ndarray, timestep: int) -> float:
        """Save a spatial saliency heatmap and return a concentration summary.

        Pixel policies have 3 * n_stack * H * W saliency entries, so a per-coordinate
        CSV is unusable. The heatmap answers "where does the action depend on the
        image"; ``top1pct_share`` answers "is that concentrated or diffuse".
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        space = self.model.policy.observation_space
        rgb_shape = space["rgb"].shape if hasattr(space, "spaces") else space.shape
        n_frames = rgb_shape[0] // 3 if len(rgb_shape) == 3 and rgb_shape[0] <= 12 else 1
        size_h, size_w = rgb_shape[-2], rgb_shape[-1]
        frames = saliency.reshape(n_frames, 3, size_h, size_w)
        heat = frames.max(axis=(0, 1))          # where *any* frame/channel matters
        total = float(saliency.sum())
        top = max(1, int(0.01 * saliency.size))
        top1pct = float(np.sort(saliency)[-top:].sum() / max(total, 1e-12))

        saliency_dir = self.output / "saliency"
        saliency_dir.mkdir(exist_ok=True)
        fig, ax = plt.subplots(figsize=(3.2, 3.2))
        ax.imshow(heat, cmap="magma")
        ax.set_title(f"{self.arch}/{self.agent} s{self.seed} t={timestep}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(saliency_dir / f"{self.arch}_{self.agent}_seed{self.seed}_t{timestep}.png", dpi=120)
        plt.close(fig)

        append_rows(self.output / "saliency_summary.csv", SALIENCY_SUMMARY_FIELDS,
                    [{"arch": self.arch, "agent": self.agent, "seed": self.seed,
                      "timestep": timestep, "saliency_total": total, "top1pct_share": top1pct}])
        return top1pct

    def _write_health(self, timestep: int) -> None:
        values = dict(self.logger.name_to_value)
        recent = self._ep_returns[-20:]
        row = {"arch": self.arch, "agent": self.agent, "seed": self.seed, "timestep": timestep,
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
