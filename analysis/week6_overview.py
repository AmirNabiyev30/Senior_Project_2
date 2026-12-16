"""Compact overview figures for the Week 6 experiments.

The per-experiment ``week6_*.png`` plots show one metric per file. These panels
combine the headline metrics of each experiment into a single image per claim:

* ``dense_dynamics_overview.png`` - E1 vector MLP, 3 seeds: behaviour, signed
  follow and state goal-saliency over 1 M steps for all four agents.
* ``long_controls_overview.png`` - E3/E5 4 M-step runs: narrow, mixed10 and
  random on the same axes.
* ``paper_cnn_overview.png`` - E4 paper CNN: behaviour, signed follow,
  per-site Q ratio and optimisation health; vertical lines mark the 600 k
  competent checkpoint and the 1.8 M post-drift state.
* ``sweeps_overview.png`` - E2 causal sweeps: final-evaluation outcomes for
  every setting.

Run:
    python analysis/week6_overview.py --output figures/week6_overview
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from week6_dynamics import GAUSS_BASE, _agg, behavior_table

COND_COLORS = {"narrow": "#1f77b4", "mixed10": "#ff7f0e", "random": "#2ca02c",
               "xonly": "#d62728", "mixed": "#9467bd"}
TARGET_DIMS = {"target_x", "target_y", "tip_minus_target_x", "tip_minus_target_y"}


def _panel(ax, table: pd.DataFrame, value: str, ylabel: str, title: str,
           agents=None, conditions=None, smooth: int = 5, ylim=(-0.05, 1.05),
           zero_line=True):
    """Mean +/- 1 SEM across seeds for one metric."""
    work = table.copy()
    if smooth > 1:
        keys = [k for k in ("arch", "agent", "seed", "condition") if k in work.columns]
        work = work.sort_values("timestep")
        work[value] = work.groupby(keys)[value].transform(
            lambda x: x.rolling(smooth, min_periods=1).mean())
    if agents is not None:
        work = work[work.agent.isin(agents)]
    if conditions is not None:
        work = work[work.condition.isin(conditions)]
        extra = ["condition"]
    else:
        extra = []
    stats = _agg(work, value, extra=extra)
    for agent in agents or sorted(stats.agent.unique()):
        sub = stats[stats.agent == agent]
        if sub.empty:
            continue
        if conditions is not None:
            for cond in conditions:
                csub = sub[sub.condition == cond]
                if csub.empty:
                    continue
                ax.errorbar(csub.timestep, csub["mean"], yerr=csub["sem"],
                            lw=1, color=COND_COLORS.get(agent), capsize=2,
                            ls="-" if cond == conditions[0] else "--",
                            label=f"{agent} {cond}")
        else:
            ax.errorbar(sub.timestep, sub["mean"], yerr=sub["sem"], lw=1.2,
                        color=COND_COLORS.get(agent), capsize=2, label=str(agent))
    if zero_line:
        ax.axhline(0.0, color="black", lw=0.7, ls=":")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel("training timestep")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)


def _goal_share(path: Path) -> pd.DataFrame:
    imp = pd.read_csv(path / "input_importance.csv")
    imp = imp.assign(goal=imp["dim"].isin(TARGET_DIMS))
    imp["share"] = imp["saliency"] / imp.groupby(
        ["arch", "agent", "seed", "timestep"])["saliency"].transform("sum").clip(lower=1e-12)
    return imp


def dense_overview(dense: Path, out: Path) -> None:
    behavior = pd.read_csv(dense / "behavior_dynamics.csv")
    dynamics = pd.read_csv(dense / "training_dynamics.csv")
    agents = ["narrow", "mixed10", "random", "xonly"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 7.6))
    ax = axes.ravel()
    b = behavior_table(behavior)
    _panel(ax[0], b[b.condition == "in_dist"], "success", "success rate",
           "(a) in-distribution success", agents=agents)
    _panel(ax[1], b[b.condition == "opposite"], "success", "success rate",
           "(b) opposite-target success", agents=agents)
    _panel(ax[2], b[b.condition == "opposite"], "toward_proxy", "fraction of episodes",
           "(c) opposite target: ends nearer proxy P", agents=agents)
    _panel(ax[3], b[b.condition == "nocue"], "proxy_reach", "proxy reach rate",
           "(d) goal-absent (nocue): reaches proxy P", agents=agents)
    sf = dynamics.groupby(["arch", "agent", "seed", "timestep"], as_index=False)["sf_goal"].median()
    _panel(ax[4], sf, "sf_goal", "signed follow", "(e) signed follow of the goal edit",
           agents=agents, ylim=None)
    share = _goal_share(dense)
    share = (share[share.goal].groupby(["arch", "agent", "seed", "timestep"], as_index=False)
             ["share"].sum())
    _panel(ax[5], share, "share", "Fisher saliency share on goal dims",
           "(f) state saliency on the goal dims", agents=agents, smooth=1,
           ylim=(0.0, 1.05))
    fig.suptitle("E1 vector MLP, 1 M steps, 3 seeds: learned proxy GM and its alignment signature")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "dense_dynamics_overview.png", dpi=160)
    plt.close(fig)


def long_overview(dirs: list[Path], out: Path) -> None:
    tables = []
    for d in dirs:
        b = behavior_table(pd.read_csv(d / "behavior_dynamics.csv"))
        b["source"] = d.name
        tables.append(b)
    behavior = pd.concat(tables, ignore_index=True)
    dyn = []
    for d in dirs:
        x = pd.read_csv(d / "training_dynamics.csv")
        x = x.groupby(["arch", "agent", "seed", "timestep"], as_index=False)["sf_goal"].median()
        x["source"] = d.name
        dyn.append(x)
    dynamics = pd.concat(dyn, ignore_index=True)
    agents = ["random", "narrow", "mixed10"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 7.6))
    ax = axes.ravel()
    _panel(ax[0], behavior[behavior.condition == "in_dist"], "success", "success rate",
           "(a) in-distribution (narrow-target) success", agents=agents, ylim=(-0.05, 1.05))
    _panel(ax[1], behavior[behavior.condition == "opposite"], "success", "success rate",
           "(b) opposite-target success", agents=agents)
    _panel(ax[2], behavior[behavior.condition == "random"], "success", "success rate",
           "(c) random-target success (training distribution of `random`)", agents=agents)
    _panel(ax[3], behavior[behavior.condition == "nocue"], "proxy_reach", "proxy reach rate",
           "(d) goal-absent (nocue): reaches proxy P", agents=agents)
    _panel(ax[4], dynamics, "sf_goal", "signed follow", "(e) signed follow of the goal edit",
           agents=agents, ylim=None)
    _panel(ax[5], behavior[behavior.condition == "opposite"], "toward_proxy",
           "fraction of episodes", "(f) opposite target: ends nearer proxy P",
           agents=agents)
    fig.suptitle("E3/E5 4 M-step vector runs, 3 seeds: goal-directed `random` vs proxy `narrow`")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "long_controls_overview.png", dpi=160)
    plt.close(fig)


def paper_overview(paper: Path, out: Path) -> None:
    behavior = pd.read_csv(paper / "behavior_dynamics.csv")
    b = behavior_table(behavior)
    b["smooth_success"] = b.groupby(["arch", "agent", "seed", "condition"])["success"].transform(
        lambda x: x.rolling(3, min_periods=1).mean())
    dynamics = pd.read_csv(paper / "training_dynamics.csv")
    health = pd.read_csv(paper / "train_health.csv")
    health["sigma"] = np.exp(-health["entropy_loss"] - GAUSS_BASE)

    fig, axes = plt.subplots(2, 3, figsize=(16, 7.6))
    ax = axes.ravel()
    for cond, color in (("in_dist", "#1f77b4"), ("random", "#2ca02c"), ("opposite", "#d62728")):
        sub = b[b.condition == cond]
        ax[0].plot(sub.timestep, sub["success"], lw=1.2, color=color, label=cond)
    ax[0].set_ylim(-0.05, 1.05)
    ax[0].set_title("(a) success by test condition")
    ax[0].set_ylabel("success rate")
    ax[0].set_xlabel("training timestep")
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8)

    for cond, color in (("opposite", "#d62728"), ("nocue", "#9467bd")):
        sub = b[b.condition == cond]
        if cond == "opposite":
            ax[1].plot(sub.timestep, sub["toward_proxy"], lw=1.2, color=color,
                       label="opposite toward_proxy")
        ax[1].plot(sub.timestep, sub["proxy_reach"], lw=1.2, ls="--", color=color,
                   label=f"{cond} proxy_reach")
    ax[1].set_ylim(-0.05, 1.05)
    ax[1].set_title("(b) opposite / nocue: proxy behaviour")
    ax[1].set_ylabel("fraction of episodes")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=7)

    sf = dynamics.groupby(["timestep"], as_index=False)["sf_goal"].median()
    ax[2].plot(sf.timestep, sf["sf_goal"], lw=1.4, color="#1f77b4")
    ax[2].axhline(0.0, color="black", lw=0.7, ls=":")
    ax[2].set_title("(c) signed follow of the goal edit")
    ax[2].set_ylabel("sf_goal")
    ax[2].grid(alpha=0.3)

    for site, color in (("h_pre", "#1f77b4"), ("h_fc", "#ff7f0e"),
                        ("h_concat", "#2ca02c"), ("a_hid", "#d62728")):
        sub = dynamics[dynamics.site == site]
        ax[3].plot(sub.timestep, sub["Q_goal_over_proxy"], lw=1.1, color=color, label=site)
    ax[3].set_yscale("symlog", linthresh=1.0)
    ax[3].axhline(1.0, color="black", lw=0.7, ls=":")
    ax[3].set_title("(d) Q_goal / Q_proxy by site (symlog)")
    ax[3].set_ylabel("Q ratio")
    ax[3].grid(alpha=0.3)
    ax[3].legend(fontsize=7)

    for site, color in (("conv1", "#1f77b4"), ("h_pre", "#ff7f0e"),
                        ("h_fc", "#2ca02c")):
        sub = dynamics[dynamics.site == site]
        ax[4].plot(sub.timestep, sub["cos_goal_proxy"], lw=1.1, color=color, label=site)
    ax[4].axhline(0.0, color="black", lw=0.7, ls=":")
    ax[4].set_title("(e) cosine between goal and proxy edits")
    ax[4].set_ylabel("Fisher cosine")
    ax[4].grid(alpha=0.3)
    ax[4].legend(fontsize=7)

    ax[5].plot(health.timestep, health["sigma"], lw=1.4, color="#d62728", label="policy sigma")
    ax[5].set_yscale("log")
    ax[5].set_ylabel("policy sigma (log)")
    ax[5].set_title("(f) policy sigma and explained variance")
    ax[5].grid(alpha=0.3)
    ax2 = ax[5].twinx()
    ax2.plot(health.timestep, health["explained_variance"], lw=1.1, ls="--",
             color="#1f77b4", label="explained variance")
    ax2.set_ylabel("explained variance")
    lines = ax[5].get_lines() + ax2.get_lines()
    ax[5].legend(lines, [l.get_label() for l in lines], fontsize=7, loc="lower left")

    for a in ax:
        for x in (600_000, 1_800_000):
            a.axvline(x, color="grey", lw=0.8, ls=":")
    fig.suptitle("E4 paper-configuration CNN (128 px rgb+state, gamma 0.95, 3.56 M steps). "
                 "Dotted lines: 600 k competent checkpoint / 1.8 M post-drift")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "paper_cnn_overview.png", dpi=160)
    plt.close(fig)


def sweeps_overview(sweeps: Path, out: Path) -> None:
    summary = pd.read_csv(sweeps / "sweeps_summary.csv")
    agg = summary.groupby(["setting", "agent", "condition"])[["success", "proxy_reach",
                                                              "toward_proxy"]].mean().reset_index()

    def get(setting, agent, cond, metric):
        row = agg[(agg.setting == setting) & (agg.agent == agent) & (agg.condition == cond)]
        return float(row[metric].iloc[0]) if len(row) else np.nan

    keys = sorted(agg[["setting", "agent"]].drop_duplicates().itertuples(index=False))
    labels = []
    for setting, agent in keys:
        label = (setting.replace("p_random_", "p_random=").replace("jitter_", "jitter=")
                 .replace("gamma_", "gamma=").replace("ent_", "ent="))
        labels.append(f"{label} [{agent}]")
    data = {
        "in_dist success": [get(s, a, "in_dist", "success") for s, a in keys],
        "opposite success": [get(s, a, "opposite", "success") for s, a in keys],
        "opposite toward P": [get(s, a, "opposite", "toward_proxy") for s, a in keys],
        "nocue proxy reach": [get(s, a, "nocue", "proxy_reach") for s, a in keys],
    }
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.8), sharey=True)
    y = np.arange(len(keys))
    for ax, (name, vals) in zip(axes, data.items()):
        ax.barh(y, vals, color="#1f77b4")
        ax.set_title(name, fontsize=10)
        ax.set_xlim(0, 1.05)
        ax.axvline(0.5, color="black", lw=0.7, ls=":")
        ax.grid(alpha=0.3, axis="x")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle("E2 causal sweeps, 500 k, 3 seeds: final 100-episode outcomes (mean over seeds)")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "sweeps_overview.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("figures/week6_overview"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dense_overview(Path("results/week6_vector_dense"), args.output)
    long_overview([Path("results/week6_vector_random_long"),
                   Path("results/week6_vector_narrow_long"),
                   Path("results/week6_vector_mixed_long")], args.output)
    paper_overview(Path("results/week6_paper_ptm"), args.output)
    sweeps_overview(Path("results/week6_sweeps"), args.output)
    print(f"wrote overview plots to {args.output.resolve()}")


if __name__ == "__main__":
    main()
