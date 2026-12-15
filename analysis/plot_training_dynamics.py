"""Plot the Week 5 training-dynamics diagnostics.

Reads the CSVs written by ``experiments/week5_reacher_dynamics.py`` and renders
one figure per diagnostic family. Every line is a mean over training seeds; the
band is +-1 standard error across seeds and is omitted for a single seed.

Run: python analysis/plot_training_dynamics.py --input results/week5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SITE_LABEL = {"conv1": "conv1 (conv features)",
              "conv2": "conv2 (conv features)",
              "h_pre": "h_pre (conv3 features)",
              "h_fc": "h_fc (image branch)",
              "h_concat": "h_concat (readout input)",
              "h_penult": "h_penult (input to last Linear)",
              "a_hid": "a_hid (actor hidden)"}
# Pre-rename labels, mapped on read so CSVs from older runs still plot.
SITE_ALIASES = {"h_trunk": "h_fc", "h_latent": "a_hid"}


def aggregate(df: pd.DataFrame, value: str) -> pd.DataFrame:
    """Mean and standard error across seeds for every (agent, timestep, [condition], [site])."""
    keys = [c for c in ("arch", "agent", "timestep", "condition", "site") if c in df.columns]
    grouped = df.groupby(keys, dropna=False)[value]
    stats = grouped.agg(["mean", "std", "count"]).reset_index()
    stats["sem"] = (stats["std"].fillna(0.0) / np.sqrt(stats["count"].clip(lower=1)))
    return stats


def line_panel(ax, stats, value_label, by_site=False):
    groups = list(stats.groupby([c for c in ("arch",) if c in stats.columns] + ["agent"]))
    for (key, agent_df) in groups:
        arch, agent = key if isinstance(key, tuple) else ("", key)
        prefix = f"{arch}/" if arch else ""
        if by_site:
            for site, site_df in agent_df.groupby("site"):
                ax.errorbar(site_df["timestep"], site_df["mean"], yerr=site_df["sem"],
                            marker="o", markersize=4, capsize=3, label=f"{prefix}{agent} / {site}")
        else:
            ax.errorbar(agent_df["timestep"], agent_df["mean"], yerr=agent_df["sem"],
                        marker="o", markersize=4, capsize=3, label=f"{prefix}{agent}")
    ax.set_ylabel(value_label)
    ax.set_xlabel("training timestep")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


def plot_dynamics(input_dir: Path, output_dir: Path) -> None:
    dynamics_path = input_dir / "training_dynamics.csv"
    if not dynamics_path.exists():
        print(f"skip: {dynamics_path} not found")
        return
    dynamics = pd.read_csv(dynamics_path)
    dynamics["site"] = dynamics["site"].replace(SITE_ALIASES)
    output_dir.mkdir(parents=True, exist_ok=True)

    present = set(dynamics["site"].unique())
    sites = [s for s in SITE_LABEL if s in present]
    fig, axes = plt.subplots(1, len(sites), figsize=(6 * len(sites), 4.5), squeeze=False)
    for ax, site in zip(axes[0], sites):
        subset = dynamics[dynamics["site"] == site]
        line_panel(ax, aggregate(subset, "Q_goal"), f"Q_goal at {SITE_LABEL.get(site, site)}")
        ax.set_yscale("symlog", linthresh=1e-6)
        ax.set_title(SITE_LABEL.get(site, site), fontsize=10)
    fig.suptitle("Fisher sensitivity to the goal edit during training")
    fig.tight_layout()
    fig.savefig(output_dir / "dynamics_fisher.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for ax, column, title in zip(axes, ("sf_goal", "sf_proxy"),
                                 ("signed follow toward the moved goal",
                                  "signed follow toward the training proxy P")):
        line_panel(ax, aggregate(dynamics, column), column)
        ax.axhline(0.0, color="black", lw=0.8, ls=":")
        ax.set_title(title, fontsize=10)
    fig.suptitle("Does the edit turn the planned step toward the new place?")
    fig.tight_layout()
    fig.savefig(output_dir / "dynamics_signed_follow.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    line_panel(axes[0], aggregate(dynamics, "rel_gain"), "relative directional gain G")
    axes[0].set_title("Fisher sensitivity per unit displacement", fontsize=10)
    line_panel(axes[1], aggregate(dynamics, "Q_goal_over_proxy"), "Q_goal / Q_proxy")
    axes[1].axhline(1.0, color="black", lw=0.8, ls=":")
    axes[1].set_title("goal vs proxy sensitivity", fontsize=10)
    fig.suptitle("Scale-free Fisher diagnostics (comparable across seeds and checkpoints)")
    fig.tight_layout()
    fig.savefig(output_dir / "dynamics_fisher_scaled.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    line_panel(ax, aggregate(dynamics, "decodability_r2"), "held-out linear R^2 of target (x, y)",
               by_site=True)
    random_r2 = dynamics["decodability_r2_random"].dropna()
    if not random_r2.empty:
        ax.axhline(float(random_r2.mean()), color="black", lw=0.9, ls="--",
                   label="random-init control")
        ax.legend(fontsize=8)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Is the goal linearly decodable from the actor?")
    fig.tight_layout()
    fig.savefig(output_dir / "dynamics_decodability.png", dpi=180)
    plt.close(fig)

    behavior_path = input_dir / "behavior_dynamics.csv"
    if behavior_path.exists():
        behavior = pd.read_csv(behavior_path)
        conditions = list(behavior["condition"].unique())
        fig, axes = plt.subplots(1, len(conditions), figsize=(4.4 * len(conditions), 4.0),
                                 sharey=True, squeeze=False)
        for ax, condition in zip(axes[0], conditions):
            subset = behavior[behavior["condition"] == condition]
            line_panel(ax, aggregate(subset, "success"), "success rate")
            ax.set_ylim(-0.05, 1.05)
            ax.set_title(condition, fontsize=10)
        fig.suptitle("Behavior while training: success by test condition")
        fig.tight_layout()
        fig.savefig(output_dir / "dynamics_behavior.png", dpi=180)
        plt.close(fig)

    importance_path = input_dir / "input_importance.csv"
    if importance_path.exists():
        importance = pd.read_csv(importance_path)
        importance["share"] = importance["saliency"] / importance.groupby(
            ["agent", "seed", "timestep"])["saliency"].transform("sum").clip(lower=1e-12)
        agents = list(importance["agent"].unique())
        fig, axes = plt.subplots(len(agents), 1, figsize=(9, 3.4 * len(agents)),
                                 sharex=True, squeeze=False)
        for ax, agent in zip(axes[:, 0], agents):
            subset = importance[importance["agent"] == agent]
            for dim, dim_df in subset.groupby("dim"):
                stats = aggregate(dim_df, "share")
                ax.plot(stats["timestep"], stats["mean"], marker="o", markersize=3, label=dim)
            ax.set_ylabel("normalized Fisher share")
            ax.set_title(f"input saliency, {agent}", fontsize=10)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7, ncol=2)
        axes[-1, 0].set_xlabel("training timestep")
        fig.suptitle("Which observation dimensions the policy reads (paper Def. 9)")
        fig.tight_layout()
        fig.savefig(output_dir / "dynamics_input_saliency.png", dpi=180)
        plt.close(fig)

    summary_path = input_dir / "saliency_summary.csv"
    if not importance_path.exists() and summary_path.exists():
        summary = pd.read_csv(summary_path)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
        line_panel(axes[0], aggregate(summary, "saliency_total"), "total pixel saliency")
        axes[0].set_yscale("symlog", linthresh=1e-8)
        axes[0].set_title("total input Fisher on the image", fontsize=10)
        line_panel(axes[1], aggregate(summary, "top1pct_share"), "share in top 1% of pixels")
        axes[1].axhline(0.01, color="black", lw=0.8, ls=":")
        axes[1].set_title("saliency concentration (0.01 = uniform)", fontsize=10)
        fig.suptitle("Where the pixel policy looks (paper Def. 9)")
        fig.tight_layout()
        fig.savefig(output_dir / "dynamics_input_saliency.png", dpi=180)
        plt.close(fig)

    health_path = input_dir / "train_health.csv"
    if health_path.exists():
        health = pd.read_csv(health_path)
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
        for ax, column, label in zip(
                axes, ("entropy_loss", "explained_variance", "ep_return_mean"),
                ("entropy loss (=-entropy)", "explained variance", "episode return")):
            line_panel(ax, aggregate(health, column), label)
        fig.suptitle("PPO training health")
        fig.tight_layout()
        fig.savefig(output_dir / "dynamics_health.png", dpi=180)
        plt.close(fig)

    print(f"Figures written to {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path("results/week5"))
    parser.add_argument("--output", type=Path, default=Path("figures/week5"))
    args = parser.parse_args()
    plot_dynamics(args.input, args.output)


if __name__ == "__main__":
    main()
