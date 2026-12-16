"""Evaluate a saved PPO checkpoint on the Reacher behaviour conditions.

The runner saves periodic checkpoints with ``--save-every`` but only runs the
full 100-episode final evaluation on the last policy. This script loads any
checkpoint through the same observation mode as the run and reuses
``experiments/week4_reacher.evaluate`` for the standard conditions, so a
competent pre-drift checkpoint can be compared with the final policy.

Run:
    python analysis/eval_checkpoint.py \
        --model results/week6_paper_ptm/models/reacher_cnn_narrow_seed0_step00600000.zip \
        --arch paper --episodes 100 --output results/week6_paper_ptm/eval_600k.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "experiments"))

from week4_reacher import CONDITIONS, METRIC_COLUMNS, evaluate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--arch", choices=["mlp", "cnn", "paper"], default="paper")
    parser.add_argument("--agent", default="narrow")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=None)
    parser.add_argument("--n-stack", type=int, default=2)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    parser.add_argument("--output", type=Path, default=None)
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

        factory = lambda **kw: ReacherTask(**kw)  # noqa: E731

    model = PPO.load(str(args.model), device="cpu")
    rows = []
    for condition in args.conditions:
        cfg = CONDITIONS[condition]
        metrics, _ = evaluate(model, args.agent, args.seed, condition, cfg,
                              args.episodes, 0, make_env=factory)
        frame = pd.DataFrame(metrics, columns=METRIC_COLUMNS)
        mean = {k: float(frame[k].mean()) for k in
                ("success", "proxy_reach", "toward_proxy", "progress", "final_dist", "true_return")}
        rows.append({"model": args.model.name, "arch": args.arch, "agent": args.agent,
                     "seed": args.seed, "condition": condition, "episodes": args.episodes,
                     **mean})
        print(f"  {condition:10s} success={mean['success']:.3f} "
              f"proxy={mean['proxy_reach']:.3f} toward={mean['toward_proxy']:.3f} "
              f"dist={mean['final_dist']:.3f}", flush=True)

    table = pd.DataFrame(rows)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.output, index=False)
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
