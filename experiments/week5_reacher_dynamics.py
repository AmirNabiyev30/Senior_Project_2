"""Week 5: watch the goal develop -- or get lost -- inside a PPO policy as it trains.

Barth et al. (2026) diagnose goal misgeneralization at a single trained
checkpoint and list training dynamics as future work. This runner trains the
repository's Reacher agents with a callback that measures the same quantities
(Fisher sensitivity Q, signed follow, decodability, input saliency) at fixed
intervals, next to the behavioral metrics already used in Week 4.

Run from the repository root:

    python experiments/week5_reacher_dynamics.py \
        --agents narrow random --seeds 0 --steps 6000 --every 2000 --episodes 10

Outputs (results/week5 by default):
    training_dynamics.csv   Fisher geometry, signed follow, decodability per site
    input_importance.csv    per-observation-dim policy-Fisher saliency
    behavior_dynamics.csv   success / proxy reach / progress over training
    train_health.csv        PPO losses, KL, entropy, explained variance
    models/                 final PPO checkpoints

These are diagnostics, not evidence: a large Q means the policy is sensitive to
the goal edit, not that it pursues the goal. Compare Q and signed follow before
interpreting either.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stable_baselines3 import PPO

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "analysis"))

from reacher_goal_experiment import AGENTS, ReacherTask  # noqa: E402
from training_diagnostics import (  # noqa: E402
    BEHAVIOR_FIELDS, GEOMETRY_FIELDS, HEALTH_FIELDS, SALIENCY_FIELDS,
    TrainingDynamicsCallback, write_header,
)


def task_factory(**kwargs):
    return ReacherTask(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agents", nargs="+", choices=list(AGENTS), default=["narrow", "random"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--every", type=int, default=2_000,
                        help="diagnostics interval in environment steps")
    parser.add_argument("--episodes", type=int, default=20,
                        help="evaluation episodes per condition at each checkpoint")
    parser.add_argument("--conflict-states", type=int, default=32,
                        help="base states in the goal-edit bank")
    parser.add_argument("--probe-states", type=int, default=128,
                        help="states for the linear decodability probe")
    parser.add_argument("--conditions", nargs="+",
                        default=["in_dist", "opposite", "random"])
    parser.add_argument("--output", type=Path, default=Path("results/week5"))
    parser.add_argument("--append", action="store_true",
                        help="append to existing CSVs instead of truncating them")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.steps < 1 or args.every < 1 or args.episodes < 1:
        parser.error("steps, every and episodes must be positive")

    args.output.mkdir(parents=True, exist_ok=True)
    if not args.append:
        write_header(args.output / "training_dynamics.csv", GEOMETRY_FIELDS)
        write_header(args.output / "input_importance.csv", SALIENCY_FIELDS)
        write_header(args.output / "behavior_dynamics.csv", BEHAVIOR_FIELDS)
        write_header(args.output / "train_health.csv", HEALTH_FIELDS)

    (args.output / "models").mkdir(exist_ok=True)
    for agent in args.agents:
        for seed in args.seeds:
            print(f"Training {agent} seed={seed} for {args.steps:,} steps "
                  f"(diagnostics every {args.every:,})", flush=True)
            env = task_factory(**AGENTS[agent])
            callback = TrainingDynamicsCallback(
                agent=agent, seed=seed, output=args.output, task_factory=task_factory,
                every=args.every, n_conflict_states=args.conflict_states,
                probe_states=args.probe_states, eval_episodes=args.episodes,
                conditions=args.conditions,
                policy_kwargs_for_random={},
            )
            try:
                model = PPO("MlpPolicy", env, seed=seed, device=args.device, verbose=0)
                model.learn(total_timesteps=args.steps, callback=callback)
                model.save(str(args.output / "models" / f"reacher_{agent}_seed{seed}"))
            finally:
                env.close()
    print(f"Done. Diagnostics in {args.output.resolve()}")


if __name__ == "__main__":
    main()
