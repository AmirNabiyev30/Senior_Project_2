"""Probe saved PPO checkpoints with a correctly sized decodability sample.

The training-time diagnostics use ``--probe-states 128`` to keep the callback
cheap. That is fewer samples than the CNN trunk's width (256), so the ridge
readout overfits and reports negative held-out R^2 for ``h_fc``/``h_pre``. This script
re-measures decodability (and, for pixel policies, where the saliency sits) on a
finished checkpoint with as many states as you ask for.

Run:
    python analysis/checkpoint_probe.py \
        --model results/week5_cnn/models/reacher_cnn_narrow_seed0.zip \
        --arch cnn --states 1024
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "experiments"))

from online_fisher import PolicyProbe, ridge_r2  # noqa: E402


def build_bank(factory, states: int, seed_base: int = 70_000):
    env = factory(target_mode="random")
    obs, targets = [], []
    try:
        for i in range(states):
            o, _ = env.reset(seed=seed_base + i)
            obs.append(o)
            targets.append(env._target())
    finally:
        env.close()
    if obs and isinstance(obs[0], dict):
        stacked = {key: np.stack([np.asarray(item[key]) for item in obs]) for key in obs[0]}
    else:
        stacked = np.asarray(obs, dtype=np.float32)
    return stacked, np.asarray(targets, dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--arch", choices=["mlp", "cnn", "paper"], default="mlp")
    parser.add_argument("--states", type=int, default=1024)
    parser.add_argument("--size", type=int, default=None,
                        help="frame size for --arch cnn (96) or paper (128)")
    parser.add_argument("--n-stack", type=int, default=2)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    parser.add_argument("--saliency-map", type=Path, default=None,
                        help="write the mean pixel saliency heatmap here (cnn only)")
    parser.add_argument("--output", type=Path, default=None,
                        help="write per-site decodability rows to this CSV")
    args = parser.parse_args()

    from stable_baselines3 import PPO

    if args.arch == "paper":
        from reacher_pixels import make_paper_env

        size = args.size or 128
        factory = lambda **kw: make_paper_env(size=size, **kw)  # noqa: E731
    elif args.arch == "cnn":
        from reacher_pixels import make_pixel_env

        size = args.size or 96
        factory = lambda **kw: make_pixel_env(size=size, n_stack=args.n_stack, **kw)  # noqa: E731
    else:
        from reacher_goal_experiment import ReacherTask

        factory = ReacherTask

    model = PPO.load(str(args.model), device="cpu")
    probe = PolicyProbe(model.policy)
    print(f"model={args.model.name} sites={probe.sites} is_image={probe.is_image}")

    obs, targets = build_bank(factory, args.states)
    rows = []
    for site in probe.sites:
        feats = probe.site(obs, site).detach().cpu().numpy()
        scores = {alpha: ridge_r2(feats, targets, alpha=alpha) for alpha in args.alphas}
        row = [f"alpha={alpha:g}: R2={scores[alpha]:+.3f}" for alpha in args.alphas]
        print(f"  {site:9s} dim={feats.shape[1]:4d} | " + "  ".join(row))
        rows.append({"model": args.model.name, "arch": args.arch, "site": site,
                     "dim": feats.shape[1],
                     **{f"r2_alpha_{str(a).replace('.', 'p')}": v for a, v in scores.items()}})
    if args.output:
        import pandas as pd

        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.output, index=False)
        print(f"  wrote {args.output}")

    rng = np.random.default_rng(0)
    noise = rng.normal(size=targets.shape)
    for alpha in args.alphas:
        print(f"  control   noise targets           | alpha={alpha:g}: "
              f"R2={ridge_r2(probe.site(obs, probe.sites[-1]).detach().cpu().numpy(), noise, alpha=alpha):+.3f}")

    if probe.is_image and args.saliency_map:
        saliency = probe.input_saliency(obs).cpu().numpy().mean(0)
        n_frames = model.policy.observation_space.shape[0] // 3
        _, h, w = model.policy.observation_space.shape
        heat = saliency.reshape(n_frames, 3, h, w).max(axis=(0, 1))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        args.saliency_map.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(heat, cmap="magma")
        ax.set_title(f"{args.model.stem}\nmean saliency ({args.states} states)", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(args.saliency_map, dpi=160)
        plt.close(fig)
        top = max(1, int(0.01 * saliency.size))
        print(f"  saliency top-1% share={np.sort(saliency)[-top:].sum()/saliency.sum():.3f}"
              f" -> {args.saliency_map}")


if __name__ == "__main__":
    main()
