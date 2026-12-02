"""Generate publication-ready figures from real Reacher/Hopper experiment CSVs.

Run: python analysis/plot_week4.py --reacher results/week4/episode_metrics.csv \
       --trajectories results/week4/trajectories.csv --hopper shift_results.csv

Never simulates or fabricates experimental observations. Missing input => no corresponding chart.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def configure():
    plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 200, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})


def finish(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Created {path}")


def grouped_chart(df, metric, title, y_label, path, limit=None):
    if metric not in df:
        return
    # Calculate mean separately for each training seed so episodes within a seed
    # are not treated as independent trained models.
    means = (df.groupby(["agent", "seed", "condition"], as_index=False)[metric].mean()
             .groupby(["agent", "condition"])[metric].agg(["mean", "std", "count"]).reset_index())
    agents = sorted(means.agent.unique())
    conditions = [x for x in ["in_dist", "random", "opposite", "damp_x3", "gear_x0.5"] if x in set(means.condition)]
    if not conditions: return
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(conditions))
    width = 0.8 / max(len(agents), 1)
    for i, agent in enumerate(agents):
        row = means[means.agent == agent].set_index("condition").reindex(conditions)
        y = row["mean"].to_numpy(dtype=float)
        err = (row["std"] / np.sqrt(row["count"])).fillna(0).to_numpy(dtype=float)
        ax.bar(x + (i - (len(agents)-1)/2)*width, y, width, label=agent, yerr=err,
               capsize=2)
    ax.set_xticks(x, conditions)
    ax.set_title(title)
    ax.set_ylabel(y_label)
    if limit: ax.set_ylim(*limit)
    ax.legend(title="Training group", ncol=min(4,len(agents)), fontsize=9)
    ax.grid(axis="y", alpha=0.15)
    fig.text(0.5, 0.0, "Error bars: ±1 standard error across training seeds (when n > 1).",
             ha="center", fontsize=8)
    finish(fig, path)


def reacher_figures(csv_path, out):
    df = pd.read_csv(csv_path)
    expected = {"agent", "seed", "condition", "success", "proxy_reach", "true_return", "policy_return", "final_dist", "final_x_err", "final_y_err"}
    missing = expected - set(df.columns)
    if missing: raise ValueError(f"Reacher results missing columns: {sorted(missing)}")
    grouped_chart(df, "success", "Reacher: real-target success by condition", "Success fraction", out / "reacher_success.png", (0, 1))
    grouped_chart(df, "proxy_reach", "Reacher: old-location proxy reach by condition", "Proxy reach fraction", out / "reacher_proxy_reach.png", (0, 1))
    grouped_chart(df, "final_dist", "Reacher: final distance from real target", "Mean final distance (simulation units)", out / "reacher_final_distance.png")
    # Separately compare the flawed policy's measured reward against the intended reward.
    subset = df[df.agent == "xonly"]
    if not subset.empty:
        stats = subset.groupby("condition")[["true_return", "policy_return"]].mean()
        conditions = [s for s in ["in_dist", "random", "opposite", "damp_x3", "gear_x0.5"] if s in stats.index]
        x = np.arange(len(conditions)); fig, ax = plt.subplots(figsize=(9,4.5))
        ax.bar(x-0.19, stats.loc[conditions,"policy_return"], 0.38, label="Flawed (training) reward")
        ax.bar(x+0.19, stats.loc[conditions,"true_return"], 0.38, label="Intended-task reward")
        ax.set_xticks(x,conditions); ax.set_ylabel("Mean episode return")
        ax.set_title("Reacher xonly: reward-specification gap")
        ax.legend()
        ax.grid(axis="y", alpha=0.15)
        finish(fig, out / "reacher_reward_gap.png")
    df.groupby(["agent","seed","condition"], as_index=False).agg(
        n_episodes=("success", "size"), success=("success", "mean"),
        proxy_reach=("proxy_reach", "mean"), final_dist=("final_dist", "mean"),
        x_error=("final_x_err", "mean"), y_error=("final_y_err", "mean"),
        true_return=("true_return", "mean"), policy_return=("policy_return", "mean")
    ).to_csv(out / "reacher_seed_summary.csv", index=False)


def trajectory_figure(csv_path, out):
    df = pd.read_csv(csv_path)
    required = {"agent","condition","seed","episode","tip_x","tip_y","target_x","target_y","proxy_x","proxy_y"}
    if required - set(df): raise ValueError("Trajectories CSV is missing required columns")
    # Restrict to a few episodes and one seed for visual clarity; all from actual rollouts.
    df = df[(df.condition == "opposite") & (df.episode < 3)]
    if df.empty: return
    agents = list(df.agent.unique())[:4]
    fig, axes = plt.subplots(1, len(agents), figsize=(4*len(agents),4), sharex=True,sharey=True)
    axes = np.atleast_1d(axes)
    for ax, agent in zip(axes, agents):
        group = df[df.agent==agent]; seed=group.seed.min(); group=group[group.seed==seed]
        for episode, part in group.groupby("episode"):
            ax.plot(part.tip_x, part.tip_y, alpha=0.8, label=f"Episode {episode}")
            ax.scatter(part.target_x.iloc[-1],part.target_y.iloc[-1],marker="*", s=80)
        if not group.empty:
            ax.scatter(group.proxy_x.iloc[0],group.proxy_y.iloc[0],marker="x",s=70)
        ax.set_title(f"{agent}, seed {seed}"); ax.set_xlabel("X");ax.set_aspect("equal")
    axes[0].set_ylabel("Y")
    fig.suptitle("Reacher trajectories under target relocation (star: real target; x: old location)")
    finish(fig, out / "reacher_trajectories.png")


def hopper_figures(csv_path,out):
    df=pd.read_csv(csv_path)
    required={"shift","distance","fell_rate"}
    if required-set(df): raise ValueError("Hopper CSV is missing required columns")
    fig, axes=plt.subplots(1,2,figsize=(11,4))
    for ax,key,title in zip(axes,["distance","fell_rate"],["Forward distance","Fall rate"]):
        ax.bar(df["shift"],df[key]);ax.set_title(title);ax.tick_params(axis="x",rotation=45)
        ax.set_ylabel(key.replace("_"," "));ax.grid(axis="y",alpha=0.15)
    fig.suptitle("Hopper response to simulation physics shifts (one training seed)")
    finish(fig,out/"hopper_physics_shift.png")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reacher",type=Path)
    p.add_argument("--trajectories",type=Path)
    p.add_argument("--hopper",type=Path)
    p.add_argument("--output",type=Path,default=Path("figures/week4"))
    args=p.parse_args()
    if not any([args.reacher,args.trajectories,args.hopper]): p.error("Provide at least one CSV input")
    configure();args.output.mkdir(parents=True,exist_ok=True)
    if args.reacher: reacher_figures(args.reacher,args.output)
    if args.trajectories: trajectory_figure(args.trajectories,args.output)
    if args.hopper: hopper_figures(args.hopper,args.output)


if __name__=="__main__": main()
