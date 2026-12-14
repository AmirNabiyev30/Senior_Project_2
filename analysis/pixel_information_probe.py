"""Is the fingertip-to-target offset recoverable from a rendered frame at all?

PPO's failure on pixels is ambiguous: either the information is present and the
agent is sample-inefficient, or the frame simply does not resolve the geometry.
This script answers that directly with *supervised* regression: collect frames
from random rollouts, fit the same CNN trunk to predict ``fingertip - target``,
and report test-set error in metres.

Interpretation: success needs the fingertip within 0.03 m of the target, so a
regressor whose error is a large fraction of 3 cm bounds what any policy can do
from these frames.

Run:
    python analysis/pixel_information_probe.py --size 96 --frames 20000
    python analysis/pixel_information_probe.py --size 160 --frames 12000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "experiments"))


def collect(factory, frames: int, seed: int = 0):
    env = factory(target_mode="random")
    rng = np.random.default_rng(seed)
    obs, labels = [], []
    try:
        env.reset(seed=seed)
        while len(obs) < frames:
            action = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            o, _, term, trunc, _ = env.step(action)
            if term or trunc:
                o, _ = env.reset()
            if rng.random() < 0.5:      # keep transitions from the whole episode
                obs.append(o)
                labels.append(env._tip() - env._target())
    finally:
        env.close()
    return np.asarray(obs), np.asarray(labels, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--n-stack", type=int, default=2)
    parser.add_argument("--frames", type=int, default=20000)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--features-dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    from reacher_pixels import ReacherCNN, make_pixel_env

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    factory = lambda **kw: make_pixel_env(size=args.size, n_stack=args.n_stack, **kw)  # noqa: E731

    print(f"collecting {args.frames} frames at {args.size}px ...", flush=True)
    obs, labels = collect(factory, args.frames)
    print(f"  frames={obs.shape} labels mean={labels.mean(0).round(3)} "
          f"std={labels.std(0).round(3)} |label| median={np.median(np.linalg.norm(labels, axis=1)):.3f}")

    split = int(len(obs) * 0.8)
    # Keep frames as uint8 and convert per minibatch: a full float32 copy of
    # 16k frames at 160px is ~10 GB and does not fit on a 16 GB machine.
    x_train = obs[:split]
    y_train = torch.as_tensor(labels[:split], device=device)
    x_test = torch.as_tensor(obs[split:], dtype=torch.float32, device=device) / 255.0
    y_test = torch.as_tensor(labels[split:], device=device)

    net = nn.Sequential(
        ReacherCNN(_space(obs), features_dim=args.features_dim),
        nn.Linear(args.features_dim, 2),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()

    n = len(x_train)
    for epoch in range(args.epochs):
        perm = torch.randperm(n, device=device)
        total = 0.0
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            batch = torch.as_tensor(x_train[idx.cpu().numpy()], dtype=torch.float32,
                                    device=device) / 255.0
            opt.zero_grad()
            loss = loss_fn(net(batch), y_train[idx])
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        if epoch % 5 == 4 or epoch == args.epochs - 1:
            with torch.no_grad():
                pred = net(x_test)
                mae = (pred - y_test).abs().mean().item()
                dist_err = (torch.linalg.vector_norm(pred - y_test, dim=1)).mean().item()
            print(f"  epoch {epoch+1:2d}: train mse={total/n:.5f} | test MAE/axis={mae:.4f} m "
                  f"| mean offset error={dist_err:.4f} m", flush=True)

    with torch.no_grad():
        pred = net(x_test)
        dist_err = torch.linalg.vector_norm(pred - y_test, dim=1).cpu().numpy()
    print(f"\nfinal: mean error {dist_err.mean():.4f} m, median {np.median(dist_err):.4f} m, "
          f"p90 {np.percentile(dist_err, 90):.4f} m")
    print(f"success needs < 0.030 m; fraction within 0.03 m: {(dist_err < 0.03).mean():.3f}")


def _space(obs: np.ndarray):
    from gymnasium import spaces

    return spaces.Box(0, 255, shape=obs.shape[1:], dtype=np.uint8)


if __name__ == "__main__":
    main()
