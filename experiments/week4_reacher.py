"""Week 4 reproducible Reacher runs: multi-seed training + episode-level evidence.

Run from repository root:
    python experiments/week4_reacher.py --seeds 0 1 2 --steps 200000 --episodes 100

Requires: gymnasium[mujoco], stable-baselines3, numpy.
Uses ReacherTask and apply_physics from the original Week 2 implementation.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reacher_goal_experiment import AGENTS, ReacherTask, apply_physics, P, SUCCESS_DIST

CONDITIONS = {
    "in_dist": {"target_mode": "narrow"},
    "random": {"target_mode": "random"},
    "opposite": {"target_mode": "opposite"},
    "damp_x3": {"target_mode": "random", "damping": 3.0},
    "gear_x0.5": {"target_mode": "random", "gear": 0.5},
    # Goal-cue-absent chance check (paper's "nocue"): the target is parked out of
    # frame and out of reach, so any proxy reaching is goal-independent.
    "nocue": {"target_mode": "nocue"},
}
METRIC_COLUMNS = ["agent", "seed", "condition", "episode", "steps", "success", "proxy_reach",
                  "toward_proxy", "progress", "final_dist", "final_x_err", "final_y_err",
                  "true_return", "policy_return", "starting_dist"]
TRAJECTORY_COLUMNS = ["agent", "seed", "condition", "episode", "step", "tip_x", "tip_y",
                      "target_x", "target_y", "proxy_x", "proxy_y"]


def evaluate(model, name: str, seed: int, condition: str, cfg: dict, episodes: int,
             trajectory_episodes: int, make_env=None):
    # Keeping target/reward physics independent between episodes reduces ambiguity.
    reward_mode = "xonly" if name == "xonly" else "true"
    if make_env is None:
        env = ReacherTask(target_mode=cfg["target_mode"], reward_mode=reward_mode)
    else:
        # Pixel-observation runs evaluate on the same observation mode they trained on.
        env = make_env(target_mode=cfg["target_mode"], reward_mode=reward_mode)
    apply_physics(env, damping=cfg.get("damping", 1.0), gear=cfg.get("gear", 1.0))
    metrics, trajectories = [], []
    try:
        for episode in range(episodes):
            # Same evaluation states for every trained agent and training seed.
            obs, _ = env.reset(seed=10000 + episode)
            start_distance = env.init_dist
            true_return = policy_return = 0.0
            tip = env._tip()
            target = env._target()
            if episode < trajectory_episodes:
                trajectories.append([name, seed, condition, episode, 0, *tip, *target, *P])
            steps = 0
            for step in range(1, 51):
                # MPS has no float64; uint8 image observations must stay uint8 so
                # SB3 keeps treating the space as an image (and normalises by 255).
                # Dict observations (rgb + state) are passed through untouched.
                obs_in = obs
                if isinstance(obs, np.ndarray) and np.issubdtype(obs.dtype, np.floating):
                    obs_in = obs.astype(np.float32)
                action, _ = model.predict(obs_in, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                policy_return += float(reward)
                true_return += float(info["reward_dist"] + info["reward_ctrl"])
                steps = step
                if episode < trajectory_episodes:
                    tip, target = env._tip(), env._target()
                    trajectories.append([name, seed, condition, episode, step, *tip, *target, *P])
                if terminated or truncated:
                    break
            tip, target = env._tip(), env._target()
            distance = float(np.linalg.norm(tip - target))
            target_far = float(np.linalg.norm(target - P)) > 2 * SUCCESS_DIST
            metrics.append([
                name, seed, condition, episode, steps,
                int(distance < SUCCESS_DIST),
                int(target_far and np.linalg.norm(tip - P) < SUCCESS_DIST),
                int(target_far and np.linalg.norm(tip - P) < distance),
                float(1 - distance / max(start_distance, 1e-6)),
                distance, abs(float(tip[0] - target[0])), abs(float(tip[1] - target[1])),
                true_return, policy_return, start_distance,
            ])
    finally:
        env.close()
    return metrics, trajectories


def write_rows(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--agents", nargs="+", choices=list(AGENTS), default=list(AGENTS))
    parser.add_argument("--trajectory-episodes", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("results/week4"))
    args = parser.parse_args()
    if args.steps <= 0 or args.episodes <= 0 or args.trajectory_episodes < 0:
        parser.error("steps and episodes must be positive; trajectory-episodes cannot be negative")
    all_metrics, all_trajectories = [], []
    (args.output / "models").mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for name in args.agents:
            print(f"Training {name} seed={seed} for {args.steps:,} steps", flush=True)
            env = ReacherTask(**AGENTS[name])
            try:
                model = PPO("MlpPolicy", env, seed=seed, verbose=0)
                model.learn(total_timesteps=args.steps)
                model.save(str(args.output / "models" / f"reacher_{name}_seed{seed}"))
            finally:
                env.close()
            for condition, cfg in CONDITIONS.items():
                print(f"  Evaluating {condition}", flush=True)
                metrics, trajectories = evaluate(model, name, seed, condition, cfg, args.episodes,
                                                  args.trajectory_episodes)
                all_metrics.extend(metrics)
                all_trajectories.extend(trajectories)
                # Checkpoint CSVs to avoid losing every run if later training fails.
                write_rows(args.output / "episode_metrics.csv", METRIC_COLUMNS, all_metrics)
                write_rows(args.output / "trajectories.csv", TRAJECTORY_COLUMNS, all_trajectories)
    print(f"Done. Real results in {args.output.resolve()}")


if __name__ == "__main__":
    main()
