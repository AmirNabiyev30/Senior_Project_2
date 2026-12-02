"""Activation-Fisher *projection* for a trained SB3 PPO Reacher MLP.

For last actor latent h with diagonal-Gaussian policy N(W h+b, diag(sigma²)),
Q_e = (delta h)^T F_h (delta h) = sum_i ((mu_i(h_e)-mu_i(h)) / sigma_i)^2.
Because the policy head is affine and sigma is state-independent, KL(pi||pi_e)=Q_e/2.
This is NOT the full Fisher matrix, multi-layer tracing, nor Barth's Signed Follow.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
import torch
from stable_baselines3 import PPO
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
from reacher_goal_experiment import ReacherTask, P, OPP


def gaussian_fisher_projection(mu0, mu1, log_std):
    """Last-layer Fisher quadratic and KL for same-variance diagonal Gaussian."""
    delta = (mu1 - mu0) / torch.exp(log_std)
    q = torch.sum(delta.square(), dim=-1)
    return q, 0.5 * q


def actor_mean(model, observation):
    obs_tensor = torch.as_tensor(observation, dtype=torch.float32, device=model.device).reshape(1, -1)
    policy = model.policy
    features = policy.extract_features(obs_tensor)
    latent_pi = policy.mlp_extractor.forward_actor(features)
    mean = policy.action_net(latent_pi)
    return mean.detach(), policy.log_std.detach()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("results/week4/models"))
    parser.add_argument("--agents", nargs="+", default=["narrow", "random", "mixed10", "xonly"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--output", type=Path, default=Path("results/week4/fisher_projection.csv"))
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("samples must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        fields = ["agent", "seed", "sample", "Q_e", "kl_action", "mean_shift_l2"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for agent in args.agents:
            for seed in args.seeds:
                path = args.models / f"reacher_{agent}_seed{seed}.zip"
                if not path.exists():
                    print(f"Skipping missing trained model: {path}", flush=True)
                    continue
                policy = PPO.load(str(path), device="cpu")
                env = ReacherTask(target_mode="narrow")
                try:
                    for idx in range(args.samples):
                        obs, _ = env.reset(seed=40000 + idx)
                        with torch.no_grad():
                            mu_base, log_std = actor_mean(policy, obs)
                            # Change ONLY the target, leaving robot pose and velocities fixed.
                            u = env.unwrapped
                            u.data.qpos[2:4] = OPP
                            u.data.qvel[2:4] = 0.0
                            import mujoco
                            mujoco.mj_forward(u.model, u.data)
                            cf_obs = u._get_obs()
                            mu_cf, _ = actor_mean(policy, cf_obs)
                            q, kl = gaussian_fisher_projection(mu_base, mu_cf, log_std)
                            writer.writerow(dict(agent=agent, seed=seed, sample=idx,
                                Q_e=float(q.item()), kl_action=float(kl.item()),
                                mean_shift_l2=float(torch.linalg.vector_norm(mu_cf - mu_base).item())))
                    f.flush()
                finally:
                    env.close()
    print("Saved last-actor-layer Fisher projection to", args.output)

if __name__ == "__main__":
    main()
