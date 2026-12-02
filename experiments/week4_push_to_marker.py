"""Train/evaluate a simplified PushToMarker-style kinematic proxy task.

Use MLP to start; use NatureCNN (image mode) only if local compute allows.
Results are not from Barth et al.'s original MuJoCo manipulation environment.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
from stable_baselines3 import PPO
sys.path.insert(0, str(Path(__file__).resolve().parent))
from push_to_marker_prototype import PushToMarkerPrototype, PROXY

TRAIN = {"narrow": ("narrow", 0.), "mixed10": ("mixed", 0.10), "random": ("random", 0.)}
TEST = ("narrow", "random", "opposite")
FIELDS = ("model", "agent", "seed", "condition", "episode", "success", "target_distance", "proxy_reach",
          "toward_proxy", "episode_return", "length", "puck_x", "puck_y", "marker_x", "marker_y")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--architecture", choices=["mlp", "cnn"], default="mlp")
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--agents", nargs="+", choices=list(TRAIN), default=list(TRAIN))
    p.add_argument("--output", type=Path, default=Path("results/week4"))
    args = p.parse_args()
    if args.steps < 1 or args.episodes < 1:
        p.error("steps and episodes must be positive")
    obs_mode = "image" if args.architecture == "cnn" else "state"
    policy = "CnnPolicy" if args.architecture == "cnn" else "MlpPolicy"
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "models").mkdir(exist_ok=True)
    outfile = args.output / "push_episode_metrics.csv"
    with outfile.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for agent in args.agents:
            mode, p_random = TRAIN[agent]
            for seed in args.seeds:
                env = PushToMarkerPrototype(mode, p_random, obs_mode)
                print(f"Training PushToMarker {agent} {args.architecture} seed={seed} steps={args.steps}", flush=True)
                try:
                    model = PPO(policy, env, seed=seed, verbose=0, n_steps=256, batch_size=64)
                    model.learn(total_timesteps=args.steps)
                    model.save(str(args.output / "models" / f"push_{args.architecture}_{agent}_seed{seed}"))
                finally:
                    env.close()
                for condition in TEST:
                    test = PushToMarkerPrototype(condition, observation_mode=obs_mode)
                    try:
                        for ep in range(args.episodes):
                            obs, _ = test.reset(seed=10000 + ep)
                            ret = 0.
                            for i in range(test.max_steps):
                                action, _ = model.predict(obs, deterministic=True)
                                obs, r, terminated, truncated, info = test.step(action)
                                ret += float(r)
                                if terminated or truncated:
                                    break
                            proxy_distance = info["proxy_distance"]
                            far = np.linalg.norm(test.marker - PROXY) > 0.2
                            writer.writerow(dict(model=args.architecture, agent=agent, seed=seed,
                                condition=condition, episode=ep, success=int(info["success"]),
                                target_distance=info["target_distance"],
                                proxy_reach=int(far and proxy_distance < .10),
                                toward_proxy=int(far and proxy_distance < info["target_distance"]),
                                episode_return=ret, length=i + 1, puck_x=info["puck_x"],
                                puck_y=info["puck_y"], marker_x=info["marker_x"], marker_y=info["marker_y"]))
                        f.flush()
                    finally:
                        test.close()
    print("Saved actual prototype evaluations to", outfile)

if __name__ == "__main__":
    main()
