"""Probe saved PPO checkpoints with a correctly sized decodability sample.

The training-time diagnostics use ``--probe-states 128`` to keep the callback
cheap. That is fewer samples than the CNN trunk's width (256), so the ridge
readout overfits and reports negative held-out R^2 for ``h_fc``/``h_pre``. This script
re-measures decodability on a finished checkpoint with as many states as you ask
for, at every site the actor exposes (``conv1``/``conv2``/``h_pre``/``h_fc``/
``h_concat``/``a_hid`` for the paper encoder), and compares each site with two
controls:

* a **randomly-initialised network of the same architecture** (``--init-seeds``,
  the paper's init control), so "the goal is decodable" is not confused with
  "the architecture can linearly read anything";
* **noise targets** on the same features, which catches overfitting.

Run:
    python analysis/checkpoint_probe.py \
        --model results/week5_paper/models/reacher_cnn_narrow_seed0.zip \
        --arch paper --states 1024 --output results/week5_paper/probe.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "experiments"))

from online_fisher import PolicyProbe, ridge_r2, ridge_r2_cv  # noqa: E402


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
    parser.add_argument("--alphas", type=float, nargs="+", default=None,
                        help="CV ridge grid (default: online_fisher.DEFAULT_ALPHAS)")
    parser.add_argument("--saliency-map", type=Path, default=None,
                        help="write the mean pixel saliency heatmap here (cnn only)")
    parser.add_argument("--output", type=Path, default=None,
                        help="write per-site decodability rows to this CSV")
    parser.add_argument("--init-seeds", type=int, nargs="+", default=[0, 1, 2],
                        help="seeds of randomly-initialised control networks per site")
    parser.add_argument("--skip-init-control", action="store_true",
                        help="skip the random-init network control")
    parser.add_argument("--alpha-cv-folds", type=int, default=5,
                        help="folds for the ridge alpha cross-validation on the train half")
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

    def fresh_policy(seed: int):
        """Randomly-initialised policy of the loaded model's exact architecture."""
        env = factory(target_mode="random")
        try:
            kwargs = getattr(model, "policy_kwargs", {}) or {}
            return PPO(model.policy_class, env, seed=seed, device="cpu",
                       policy_kwargs=kwargs, verbose=0).policy
        finally:
            env.close()

    rng = np.random.default_rng(0)
    noise = rng.normal(size=targets.shape)
    rows = {site: {"model": args.model.name, "arch": args.arch, "site": site,
                   "states": args.states,
                   "init_seeds": (" ".join(map(str, args.init_seeds))
                                  if not args.skip_init_control else "")}
            for site in probe.sites}

    # 1) trained model, site by site
    acts = probe.activations(obs)
    for site in probe.sites:
        feats = acts[site].detach().cpu().numpy()
        r2, alpha = ridge_r2_cv(feats, targets, alphas=args.alphas,
                                folds=args.alpha_cv_folds)
        noise_r2, _ = ridge_r2_cv(feats, noise, alphas=args.alphas,
                                  folds=args.alpha_cv_folds)
        rows[site].update(dim=int(feats.shape[1]), r2_cv=r2, alpha_cv=alpha,
                          r2_noise=noise_r2)
    del acts

    # 2) randomly-initialised networks of the same architecture, per site
    if not args.skip_init_control:
        per_site = {site: [] for site in probe.sites}
        for seed in args.init_seeds:
            init_probe = PolicyProbe(fresh_policy(seed))
            if init_probe.sites != probe.sites:
                raise RuntimeError(
                    f"init control sites {init_probe.sites} != model sites {probe.sites}")
            acts = init_probe.activations(obs)
            for site in probe.sites:
                feats = acts[site].detach().cpu().numpy()
                r2, _ = ridge_r2_cv(feats, targets, alphas=args.alphas,
                                    folds=args.alpha_cv_folds)
                per_site[site].append(r2)
            del acts
        for site in probe.sites:
            vals = np.asarray(per_site[site], dtype=float)
            rows[site].update(r2_random_init=float(np.nanmean(vals)),
                              r2_random_init_std=float(np.nanstd(vals)))

    for site in probe.sites:
        row = rows[site]
        parts = [f"dim={row['dim']:5d}",
                 f"R2={row['r2_cv']:+.3f}",
                 f"(alpha={row['alpha_cv']:.2g})"]
        if "r2_random_init" in row:
            parts.append(f"init={row['r2_random_init']:+.3f}")
        parts.append(f"noise={row['r2_noise']:+.3f}")
        print(f"  {site:9s} " + "  ".join(parts))

    rows = list(rows.values())
    if args.output:
        import pandas as pd

        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.output, index=False)
        print(f"  wrote {args.output}")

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
