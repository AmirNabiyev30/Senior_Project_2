"""Week 5: watch the goal develop -- or get lost -- inside a PPO policy as it trains.

Barth et al. (2026) diagnose goal misgeneralization at a single trained
checkpoint and list training dynamics as future work. This runner trains the
repository's Reacher agents with a callback that measures the same quantities
(Fisher sensitivity Q, signed follow, decodability, input saliency) at fixed
intervals, next to the behavioral metrics already used in Week 4.

Two observation modes are supported:

``--arch mlp`` (default)
    10-dim vector observation, ``MlpPolicy``. Sites: ``h_penult``, ``a_hid``.
``--arch cnn``
    96x96 RGB frames from a fixed top-down camera, stacked 2 frames deep, with a
    Stable-Baselines3 ``NatureCNN`` trunk (256-d) and a 64/64 MLP head. Sites:
    ``h_fc``, ``h_penult``, ``a_hid``. Rendering happens in-process, so the
    vectorised env is ``DummyVecEnv``; ``SubprocVecEnv`` cannot hold a MuJoCo GL
    context in the child processes.

Run from the repository root:

    python experiments/week5_reacher_dynamics.py --arch mlp --agents narrow random \\
        --steps 20000 --every 5000 --episodes 10

    python experiments/week5_reacher_dynamics.py --arch cnn --agents narrow random \\
        --minutes 180 --every 125000 --episodes 10 --final-episodes 100

``--minutes`` is a hard wall-clock stop, so a long run cannot overrun the budget;
``--steps`` stays as an upper bound.

Outputs (results/week5 by default):
    training_dynamics.csv   Fisher geometry, signed follow, decodability per site
    input_importance.csv    per-observation-dim policy-Fisher saliency (mlp only)
    saliency_summary.csv    pixel saliency concentration (cnn only)
    saliency/*.png          spatial saliency heatmaps (cnn only)
    behavior_dynamics.csv   success / proxy reach / progress over training
    train_health.csv        PPO losses, KL, entropy, explained variance
    {arch}_episode_metrics.csv  final per-episode evaluation over all five conditions
    models/                 final PPO checkpoints plus a per-run config JSON

These are diagnostics, not evidence: a large Q means the policy is sensitive to
the goal edit, not that it pursues the goal. Compare Q and signed follow before
interpreting either.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.vec_env import DummyVecEnv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "analysis"))

from reacher_goal_experiment import AGENTS, ReacherTask  # noqa: E402
from training_diagnostics import (  # noqa: E402
    BEHAVIOR_FIELDS, GEOMETRY_FIELDS, HEALTH_FIELDS, SALIENCY_FIELDS, SALIENCY_SUMMARY_FIELDS,
    TrainingDynamicsCallback, write_header,
)

POLICIES = {"mlp": "MlpPolicy", "cnn": "CnnPolicy"}
HEAD = [64, 64]

# Barth et al. (2026) robot configuration, read from their released trainer
# (`src/gm_robotics/ppo_rgb_gm.py` + `configs/ppo_common.args`):
#   obs      {rgb 128x128x3 uint8, state}
#   encoder  NatureCNN(rgb)->256  concatenated with  Linear(state)->256   = 512
#   heads    Linear(512,512)+ReLU -> Linear(512, act|1), orthogonal init
#   log_std  init -0.5, learned;   Adam lr 3e-4, eps 1e-5
#   PPO      256 envs x 50 steps = 12,800 rollout, 8 minibatches, 8 epochs,
#            gamma 0.8, gae 0.9, clip 0.2, ent 0.0, vf 0.5, grad-norm 0.5, target_kl 0.2
# Scaled down for a 16 GB laptop while keeping the rollout/minibatch/epoch ratios:
# 64 envs x 50 steps = 3,200 rollout, 8 minibatches of 400.
PAPER = dict(arch="cnn", size=128, n_envs=64, n_steps=50, batch_size=400, n_epochs=8,
             gamma=0.8, gae_lambda=0.9, target_kl=0.2, learning_rate=3e-4,
             net_arch=[512], features_dim=512, log_std_init=-0.5, clip_range=0.2,
             ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5)
# The paper overrides this shared config for its PushToMarker / SortZones tasks:
# `config_args` adds --num_steps=100 --gamma=0.95 when env_id is a new env
# (scripts/robotics/train.py). Reacher is closest to PushToMarker, so this is the
# untested variant left in WEEK5_FOLLOWUP.md. Rollout stays 64x100=6400 with 8
# minibatches of 800 (same minibatch/rollout ratio as the 256x100 paper setting).
PAPER_PTM = dict(PAPER, n_steps=100, batch_size=800, gamma=0.95)


def ensure_header(path: Path, fields, append: bool) -> None:
    """Write a CSV header unless we are appending to an existing file.

    ``--append`` must not truncate, but a file that does not exist yet still needs
    a header: running the MLP baseline into a directory that only the CNN run has
    touched leaves ``input_importance.csv`` missing.
    """
    if not append or not path.exists():
        write_header(path, fields)


def agent_kwargs(agent: str, args) -> dict:
    """Training-env kwargs for one agent name, with the sweep overrides applied."""
    if agent == "mixed":
        p_random = 0.10 if args.p_random is None else float(args.p_random)
        cfg = dict(target_mode="mixed", p_random=p_random)
    else:
        cfg = dict(AGENTS[agent])
    cfg["jitter"] = float(args.jitter)
    if args.hide_goal_obs:
        cfg["hide_goal_obs"] = True
    return cfg


def eval_kwargs_extra(args) -> dict:
    # Evaluation conditions keep their fixed target definitions; only controls
    # that change what the policy can observe must carry over.
    return {"hide_goal_obs": True} if args.hide_goal_obs else {}


def make_env_factory(arch: str, size: int, n_stack: int, config: str = "default"):
    """Env factory for the chosen observation mode (used for training and eval)."""
    if config in ("paper", "paper_ptm"):
        from reacher_pixels import make_paper_env

        def factory(**kwargs):
            return make_paper_env(size=size, **kwargs)

        return factory
    if arch == "mlp":
        return ReacherTask
    from reacher_pixels import make_pixel_env

    def factory(**kwargs):
        return make_pixel_env(size=size, n_stack=n_stack, **kwargs)

    return factory


def make_eval_factory(arch: str, config: str, size: int, n_stack: int, args):
    """Env factory used for in-training and final evaluation (same obs mode)."""
    if arch == "mlp":
        from reacher_goal_experiment import ReacherTask

        extra = eval_kwargs_extra(args)

        def factory(**kwargs):
            return ReacherTask(**extra, **kwargs)

        return factory
    base = make_env_factory(arch, size, n_stack, config)
    extra = eval_kwargs_extra(args)

    def factory(**kwargs):
        return base(**extra, **kwargs)

    return factory


class SaveEvery(BaseCallback):
    """Save a numbered checkpoint every ``save_every`` environment steps."""

    def __init__(self, save_every: int, prefix: Path, verbose: int = 0):
        super().__init__(verbose=verbose)
        self.save_every = int(save_every)
        self.prefix = Path(prefix)
        self._next = self.save_every

    def _on_step(self) -> bool:
        if self.save_every <= 0:
            return True
        timestep = self.model.num_timesteps
        if timestep >= self._next:
            self.model.save(str(self.prefix) + f"_step{timestep:08d}")
            if self.verbose:
                print(f"  saved checkpoint at {timestep:,} steps", flush=True)
            self._next = (timestep // self.save_every + 1) * self.save_every
        return True


class TimeLimit(BaseCallback):
    """Stop training at a wall-clock budget instead of a step count."""

    def __init__(self, minutes: float, verbose: int = 1):
        super().__init__(verbose=verbose)
        self.minutes = float(minutes)
        self._start = time.monotonic()

    def _on_step(self) -> bool:
        elapsed = (time.monotonic() - self._start) / 60.0
        if self.minutes > 0 and elapsed >= self.minutes:
            print(f"  time budget reached after {elapsed:.1f} min at "
                  f"{self.model.num_timesteps:,} steps -- stopping", flush=True)
            return False
        return True


def run_one(arch: str, agent: str, seed: int, args, output: Path, factory,
            eval_factory=None) -> None:
    import torch

    policy_name = POLICIES[arch]
    activation_fn = torch.nn.ReLU if args.activation == "relu" else torch.nn.Tanh
    policy_kwargs = dict(activation_fn=activation_fn)
    algo_kwargs = dict(learning_rate=args.learning_rate, clip_range=args.clip_range,
                       ent_coef=args.ent_coef, vf_coef=args.vf_coef,
                       max_grad_norm=args.max_grad_norm, gamma=args.gamma,
                       gae_lambda=args.gae_lambda)
    if args.target_kl > 0:
        algo_kwargs["target_kl"] = args.target_kl
    if args.config in ("paper", "paper_ptm"):
        from reacher_pixels import PaperFeatureNet

        policy_name = "MultiInputPolicy"
        policy_kwargs = dict(features_extractor_class=PaperFeatureNet,
                             features_extractor_kwargs=dict(features_dim=args.features_dim),
                             net_arch=args.net_arch, activation_fn=torch.nn.ReLU,
                             ortho_init=True, log_std_init=args.log_std_init,
                             share_features_extractor=True)
    elif arch == "cnn":
        # CnnPolicy defaults to net_arch=[], i.e. the action head reads the CNN
        # features directly; request the MLP head so h_penult/a_hid exist.
        from reacher_pixels import ReacherCNN

        extractor = ReacherCNN if args.extractor == "reacher" else None
        policy_kwargs = dict(net_arch=HEAD, activation_fn=activation_fn,
                             share_features_extractor=args.share_extractor == "shared",
                             features_extractor_kwargs=dict(features_dim=args.features_dim))
        if extractor is not None:
            policy_kwargs["features_extractor_class"] = extractor
    train_cfg = agent_kwargs(agent, args)
    if args.n_envs > 1:
        train_env = DummyVecEnv([lambda: factory(**train_cfg) for _ in range(args.n_envs)])
    else:
        train_env = factory(**train_cfg)
    callbacks = [TrainingDynamicsCallback(
        light=args.diagnostics == "off",
        agent=agent, seed=seed, output=output, task_factory=eval_factory,
        every=args.every, n_conflict_states=args.conflict_states,
        probe_states=args.probe_states, eval_episodes=args.episodes,
        conditions=args.conditions, arch=arch, policy_name=policy_name,
        policy_kwargs=policy_kwargs,
        eval_env_factory=eval_factory,
    )]
    if args.save_every > 0:
        callbacks.append(SaveEvery(args.save_every,
                                   output / "models" / f"reacher_{arch}_{agent}_seed{seed}"))
    if args.minutes > 0:
        callbacks.append(TimeLimit(args.minutes))
    started = time.monotonic()
    try:
        model = PPO(policy_name, train_env, seed=seed, device=args.device, verbose=0,
                    policy_kwargs=policy_kwargs, n_steps=args.n_steps,
                    batch_size=args.batch_size, n_epochs=args.n_epochs, **algo_kwargs)
        model.learn(total_timesteps=args.steps, callback=CallbackList(callbacks))
        elapsed = time.monotonic() - started
        model.save(str(output / "models" / f"reacher_{arch}_{agent}_seed{seed}"))
    finally:
        train_env.close()

    config = dict(arch=arch, agent=agent, seed=seed, steps=int(model.num_timesteps),
                  requested_steps=args.steps, minutes_budget=args.minutes,
                  elapsed_minutes=round(elapsed / 60, 2),
                  steps_per_second=round(model.num_timesteps / max(elapsed, 1e-9), 1),
                  n_envs=args.n_envs, n_steps=args.n_steps, batch_size=args.batch_size,
                  n_epochs=args.n_epochs, size=args.size if arch == "cnn" else None,
                  n_stack=args.n_stack if arch == "cnn" else None,
                  features_dim=args.features_dim if arch == "cnn" else None,
                  activation=args.activation, config=args.config,
                  gamma=args.gamma, gae_lambda=args.gae_lambda, target_kl=args.target_kl,
                  learning_rate=args.learning_rate, net_arch=args.net_arch,
                  share_extractor=args.share_extractor if arch == "cnn" else None,
                  extractor=args.extractor if arch == "cnn" else None,
                  device=str(model.device))
    (output / "models" / f"reacher_{arch}_{agent}_seed{seed}_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8")
    print(f"  {arch}/{agent}/seed{seed}: {config['steps']:,} steps in "
          f"{config['elapsed_minutes']:.1f} min ({config['steps_per_second']:.0f} steps/s)",
          flush=True)

    if args.final_episodes > 0:
        final_eval(model, arch, agent, seed, args, output, eval_factory)


def final_eval(model, arch: str, agent: str, seed: int, args, output: Path,
               factory=None) -> None:
    """Per-episode metrics over every Week 4 condition, on the run's observation mode."""
    from week4_reacher import CONDITIONS, METRIC_COLUMNS, evaluate

    if factory is None:
        factory = make_eval_factory(arch, args.config, args.size, args.n_stack, args)
    rows = []
    for condition, cfg in CONDITIONS.items():
        metrics, _ = evaluate(model, agent, seed, condition, cfg, args.final_episodes, 0,
                              make_env=factory)
        rows.extend(metrics)
    # Arch in the filename: the Week 4 schema has no arch column and the same
    # (agent, seed) pair is trained in both observation modes.
    path = output / f"{arch}_episode_metrics.csv"
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(METRIC_COLUMNS)
        writer.writerows(rows)
    print(f"  final evaluation: {len(rows)} episodes -> {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", choices=["default", "paper", "paper_ptm"], default="default",
                        help="'paper' = Barth et al. shared arm config; 'paper_ptm' adds "
                             "their PushToMarker overrides (--num_steps=100 --gamma=0.95)")
    parser.add_argument("--diagnostics", choices=["on", "off"], default="on",
                        help="in-training inside-policy diagnostics (dict observations: off)")
    parser.add_argument("--arch", choices=list(POLICIES), default="mlp")
    parser.add_argument("--agents", nargs="+", choices=list(AGENTS) + ["mixed"],
                        default=["narrow", "random"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--steps", type=int, default=20_000, help="upper bound on env steps")
    parser.add_argument("--minutes", type=float, default=0.0,
                        help="hard wall-clock stop in minutes (0 disables)")
    parser.add_argument("--every", type=int, default=2_000,
                        help="diagnostics interval in environment steps")
    parser.add_argument("--episodes", type=int, default=20,
                        help="evaluation episodes per condition at each checkpoint")
    parser.add_argument("--final-episodes", type=int, default=0,
                        help="episodes per condition for the final five-condition evaluation")
    parser.add_argument("--conflict-states", type=int, default=32,
                        help="base states in the goal-edit bank")
    parser.add_argument("--probe-states", type=int, default=128,
                        help="states for the linear decodability probe")
    parser.add_argument("--conditions", nargs="+",
                        default=["in_dist", "opposite", "random"])
    parser.add_argument("--output", type=Path, default=Path("results/week5"))
    parser.add_argument("--append", action="store_true",
                        help="append to existing CSVs instead of truncating them")
    parser.add_argument("--skip-existing", action="store_true",
                        help="skip a (arch, agent, seed) whose final model already exists")
    parser.add_argument("--device", default=None, help="torch device (default: mps if available)")
    parser.add_argument("--size", type=int, default=96, help="frame size for --arch cnn")
    parser.add_argument("--n-stack", type=int, default=2, help="stacked frames for --arch cnn")
    parser.add_argument("--features-dim", type=int, default=256, help="NatureCNN feature width")
    parser.add_argument("--n-envs", type=int, default=16,
                        help="vectorised envs; >1 batches the per-step forward pass")
    parser.add_argument("--n-steps", type=int, default=128, help="PPO rollout per env")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--target-kl", type=float, default=0.0, help="0 disables")
    parser.add_argument("--log-std-init", type=float, default=0.0)
    parser.add_argument("--net-arch", type=int, nargs="+", default=None,
                        help="hidden widths (default: 64 64, or 512 for --config paper)")
    parser.add_argument("--extractor", choices=["nature", "reacher"], default="nature",
                        help="features extractor for --arch cnn: SB3 NatureCNN or the "
                             "stride-reduced ReacherCNN")
    parser.add_argument("--share-extractor", choices=["shared", "split"], default="shared",
                        help="split gives the actor and critic separate CNN trunks, so the "
                             "value loss cannot collapse the actor's representation")
    parser.add_argument("--p-random", type=float, default=None,
                        help="random-target fraction for agent 'mixed' (default 0.10)")
    parser.add_argument("--jitter", type=float, default=0.02,
                        help="narrow/opposite target jitter (default 0.02)")
    parser.add_argument("--hide-goal-obs", action="store_true",
                        help="mask target dims in the state observation (state-without-target)")
    parser.add_argument("--save-every", type=int, default=0,
                        help="save a numbered checkpoint every N steps (0 = final only)")
    parser.add_argument("--activation", choices=["tanh", "relu"], default=None,
                        help="actor/critic hidden activation (default: relu for cnn, tanh for mlp)")
    args = parser.parse_args()
    if args.steps < 1 or args.every < 1 or args.episodes < 1:
        parser.error("steps, every and episodes must be positive")
    if args.net_arch is None:
        args.net_arch = (list(PAPER["net_arch"]) if args.config in ("paper", "paper_ptm")
                         else list(HEAD))
    if args.config in ("paper", "paper_ptm"):
        # Paper values replace the defaults; the only deliberate deviation is the
        # env count (hardware), with minibatch/epoch ratios preserved.
        preset = PAPER_PTM if args.config == "paper_ptm" else PAPER
        args.arch = "cnn"
        for key in ("size", "n_envs", "n_steps", "batch_size", "n_epochs", "gamma",
                    "gae_lambda", "target_kl", "learning_rate", "features_dim",
                    "log_std_init", "clip_range", "ent_coef", "vf_coef", "max_grad_norm"):
            setattr(args, key, preset[key])
        print(f"{args.config} config: obs=rgb{args.size}+state, rollout={args.n_envs}x{args.n_steps}, "
              f"minibatch={args.batch_size}, epochs={args.n_epochs}, gamma={args.gamma}, "
              f"gae={args.gae_lambda}, target_kl={args.target_kl}", flush=True)
    if args.activation is None:
        # A tanh head saturates on the CNN's unbounded ReLU features: gradients and
        # policy-Fisher quantities go to exactly zero while the trunk still carries
        # the goal. The vector baseline keeps SB3's default tanh.
        args.activation = "relu" if args.arch == "cnn" else "tanh"
    if args.device is None:
        import torch

        # MPS only pays off for the CNN; the tiny MLP is faster on CPU and SB3
        # warns that GPU utilisation is poor for non-CNN policies.
        use_mps = args.arch == "cnn" and torch.backends.mps.is_available()
        args.device = "mps" if use_mps else "cpu"

    args.output.mkdir(parents=True, exist_ok=True)
    if args.diagnostics == "on":
        ensure_header(args.output / "training_dynamics.csv", GEOMETRY_FIELDS, args.append)
        ensure_header(args.output / "behavior_dynamics.csv", BEHAVIOR_FIELDS, args.append)
        if args.config in ("paper", "paper_ptm") or args.arch == "mlp":
            ensure_header(args.output / "input_importance.csv", SALIENCY_FIELDS, args.append)
        if args.config in ("paper", "paper_ptm") or args.arch == "cnn":
            ensure_header(args.output / "saliency_summary.csv", SALIENCY_SUMMARY_FIELDS, args.append)
    ensure_header(args.output / "train_health.csv", HEALTH_FIELDS, args.append)
    (args.output / "models").mkdir(exist_ok=True)

    factory = make_env_factory(args.arch, args.size, args.n_stack, args.config)
    eval_factory = make_eval_factory(args.arch, args.config, args.size, args.n_stack, args)
    for agent in args.agents:
        for seed in args.seeds:
            model_path = args.output / "models" / f"reacher_{args.arch}_{agent}_seed{seed}.zip"
            if args.skip_existing and model_path.exists():
                print(f"Skipping {args.arch}/{agent}/seed{seed}: checkpoint exists", flush=True)
                continue
            print(f"Training {args.arch} {agent} seed={seed} "
                  f"(steps<={args.steps:,}, minutes<={args.minutes or 'off'}, "
                  f"diagnostics every {args.every:,})", flush=True)
            run_one(args.arch, agent, seed, args, args.output, factory, eval_factory)
    print(f"Done. Diagnostics in {args.output.resolve()}")


if __name__ == "__main__":
    main()
