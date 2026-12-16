"""Week 6 training-dynamics analysis: behaviour + all alignment metrics over training.

Reads the CSV directory written by ``experiments/week5_reacher_dynamics.py``
(``training_dynamics.csv``, ``behavior_dynamics.csv``, ``train_health.csv``,
optional ``input_importance.csv`` / ``saliency_summary.csv`` / ``*_episode_metrics.csv``)
and writes:

* ``transitions.csv`` - per (arch, agent, seed) the steps at which the agent
  learns the training target, starts/keeps seeking the proxy, and (if ever)
  loses the in-distribution skill again;
* aggregated trajectory CSVs and plots (mean +/- 1 SEM across seeds).

Run:
    python analysis/week6_dynamics.py --input results/week6_vector_dense
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONDITIONS = ("in_dist", "opposite", "random", "nocue")
AGENT_ORDER = ("narrow", "mixed10", "random", "xonly", "mixed")
SITE_PREF = ("a_hid", "h_concat")
# entropy_loss is logged as -H for a diagonal Gaussian (H = 1.4189 + ln sigma).
GAUSS_BASE = 1.4189


def _smooth(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=1).mean()


def behavior_table(behavior: pd.DataFrame) -> pd.DataFrame:
    """Per (arch, agent, seed, timestep, condition) mean over evaluation episodes."""
    keys = ["arch", "agent", "seed", "timestep", "condition"]
    return behavior.groupby(keys)[["success", "proxy_reach", "toward_proxy",
                                   "progress", "final_dist", "true_return"]].mean().reset_index()


def transitions(behavior: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Derive transition steps per (arch, agent, seed).

    ``t_half``/``t_full``: first timestep with smoothed in-distribution success
    >= 0.5 / >= 0.8. ``t_gap``: first step with the in-distribution minus
    opposite success gap >= 0.5. ``t_proxy``: first step with opposite
    toward-proxy >= 0.75. ``t_nocue``: first step with nocue proxy reach >= 0.5.
    ``t_drop``: first step after ``t_full`` where in-distribution success < 0.5
    for 3 consecutive checkpoints (the late-training collapse).
    """
    rows = []
    for (arch, agent, seed), group in behavior_table(behavior).groupby(
            ["arch", "agent", "seed"]):
        wide = group.pivot(index="timestep", columns="condition")
        in_dist = _smooth(wide["success"]["in_dist"], window) if "in_dist" in wide["success"] else None
        opposite = _smooth(wide["success"]["opposite"], window) if "opposite" in wide["success"] else None
        toward = (_smooth(wide["toward_proxy"]["opposite"], window)
                  if "toward_proxy" in wide and "opposite" in wide["toward_proxy"] else None)
        nocue_proxy = (_smooth(wide["proxy_reach"]["nocue"], window)
                       if "proxy_reach" in wide and "nocue" in wide["proxy_reach"] else None)

        def first_ge(series, threshold):
            if series is None:
                return np.nan
            hit = series[series >= threshold]
            return int(hit.index[0]) if len(hit) else np.nan

        t_half = first_ge(in_dist, 0.5)
        t_full = first_ge(in_dist, 0.8)
        t_gap = np.nan
        if in_dist is not None and opposite is not None:
            gap = in_dist - opposite
            hit = gap[gap >= 0.5]
            t_gap = int(hit.index[0]) if len(hit) else np.nan
        t_proxy = first_ge(toward, 0.75)
        t_nocue = first_ge(nocue_proxy, 0.5)

        t_drop = np.nan
        if in_dist is not None and np.isfinite(t_full):
            after = in_dist.loc[in_dist.index > t_full]
            below = (after < 0.5).astype(int)
            if len(below) >= 3:
                # three consecutive checkpoints below 0.5
                run = below.groupby((below != below.shift()).cumsum()).transform("sum")
                hits = below[(run >= 3) & (below == 1)]
                if len(hits):
                    t_drop = int(hits.index[0])
        rows.append({
            "arch": arch, "agent": agent, "seed": seed,
            "t_half": t_half, "t_full": t_full, "t_gap": t_gap,
            "t_proxy": t_proxy, "t_nocue": t_nocue, "t_drop": t_drop,
            "final_in_dist": float(in_dist.iloc[-1]) if in_dist is not None else np.nan,
            "final_opposite": float(opposite.iloc[-1]) if opposite is not None else np.nan,
            "max_in_dist": float(in_dist.max()) if in_dist is not None else np.nan,
        })
    return pd.DataFrame(rows)


def _agg(df: pd.DataFrame, value: str, extra=()) -> pd.DataFrame:
    keys = ["arch", "agent", "timestep", *extra]
    keys = [k for k in keys if k in df.columns]
    grouped = df.groupby(keys, dropna=False)[value].agg(["mean", "std", "count"]).reset_index()
    grouped["sem"] = grouped["std"].fillna(0.0) / np.sqrt(grouped["count"].clip(lower=1))
    return grouped


def _curve_panel(ax, stats, value, ylabel, agents, conditions=None):
    for agent in agents:
        subset = stats[stats.agent == agent]
        if subset.empty:
            continue
        if conditions is not None:
            for cond, cond_df in subset.groupby("condition"):
                ax.errorbar(cond_df["timestep"], cond_df["mean"], yerr=cond_df["sem"],
                            marker=".", markersize=2, lw=1, capsize=2,
                            label=f"{agent}/{cond}")
        else:
            ax.errorbar(subset["timestep"], subset["mean"], yerr=subset["sem"],
                        marker=".", markersize=2, lw=1, capsize=2, label=str(agent))
    ax.set_ylabel(ylabel)
    ax.set_xlabel("training timestep")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)


def plot_dynamics(path: Path, out: Path, agents=None, site: str | None = None,
                  smooth: int = 5) -> None:
    behavior = pd.read_csv(path / "behavior_dynamics.csv")
    dynamics = pd.read_csv(path / "training_dynamics.csv")
    health = pd.read_csv(path / "train_health.csv") if (path / "train_health.csv").exists() else None
    out.mkdir(parents=True, exist_ok=True)
    if agents is None:
        agents = [a for a in AGENT_ORDER if a in set(behavior.agent)]
        agents += sorted(set(behavior.agent) - set(agents))

    # 1. behaviour: success per condition (mean over evaluation episodes, then over seeds)
    bmean = behavior.groupby(["arch", "agent", "seed", "timestep", "condition"])[
        ["success", "proxy_reach", "toward_proxy", "progress", "final_dist"]].mean().reset_index()
    if smooth > 1:
        bmean = bmean.sort_values("timestep")
        for col in ("success", "proxy_reach", "toward_proxy", "progress", "final_dist"):
            bmean[col] = (bmean.groupby(["arch", "agent", "seed", "condition"])[col]
                          .transform(lambda x: x.rolling(smooth, min_periods=1).mean()))
    conds = [c for c in CONDITIONS if c in set(bmean.condition)]
    fig, axes = plt.subplots(1, len(conds), figsize=(4.2 * len(conds), 3.8), squeeze=False)
    for ax, cond in zip(axes[0], conds):
        stats = _agg(bmean[bmean.condition == cond], "success")
        _curve_panel(ax, stats, "success", "success rate", agents)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(cond, fontsize=10)
    fig.suptitle("Goal-directed success by test condition (mean +/- 1 SEM over seeds)")
    fig.tight_layout()
    fig.savefig(out / "week6_behavior_success.png", dpi=160)
    plt.close(fig)

    # 2. proxy-seeking behaviour
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), squeeze=False)
    opp = bmean[bmean.condition == "opposite"]
    _curve_panel(axes[0, 0], _agg(opp, "toward_proxy"), "toward_proxy",
                 "opposite: toward_proxy", agents)
    axes[0, 0].set_ylim(-0.05, 1.05)
    axes[0, 0].set_title("opposite targets: ends nearer the proxy P", fontsize=10)
    noc = bmean[bmean.condition == "nocue"]
    _curve_panel(axes[0, 1], _agg(noc, "proxy_reach"), "proxy_reach",
                 "nocue: proxy_reach", agents)
    axes[0, 1].set_ylim(-0.05, 1.05)
    axes[0, 1].set_title("goal-absent (nocue): reaches proxy P", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "week6_behavior_proxy.png", dpi=160)
    plt.close(fig)

    # 3. alignment metrics at every reported actor site
    site_order = [s for s in ("conv1", "conv2", "h_pre", "h_fc", "h_concat",
                              "h_penult", "a_hid") if s in set(dynamics.site)]
    for metric, title, scale in (
        ("Q_goal", "Q_goal", "symlog"),
        ("Q_goal_over_proxy", "Q_goal / Q_proxy", "linear"),
        ("cos_goal_proxy", "cos(goal edit, proxy edit)", "linear"),
        ("sf_goal", "signed follow of the goal edit", "linear"),
        ("sf_proxy", "signed follow of the proxy edit", "linear"),
        ("rel_gain", "relative directional gain", "linear"),
    ):
        if metric not in dynamics.columns:
            continue
        if metric in ("sf_goal", "sf_proxy"):
            # Signed follow is computed from the action mean, so it is identical
            # at every site. Plot it once instead of repeating the same curve.
            d_global = (dynamics.groupby(["arch", "agent", "seed", "timestep"], as_index=False)
                        [metric].median())
            fig, ax = plt.subplots(figsize=(5.8, 3.8))
            _curve_panel(ax, _agg(d_global, metric), metric, metric, agents)
            ax.axhline(0.0, color="black", lw=0.8, ls=":")
            ax.set_title(f"{title} over training\n(action space, mean +/- 1 SEM over seeds)",
                         fontsize=10)
            fig.tight_layout()
            fig.savefig(out / f"week6_align_{metric}.png", dpi=160)
            plt.close(fig)
            continue
        if site is not None:
            shown = [site]
        else:
            shown = site_order
        fig, axes = plt.subplots(1, len(shown), figsize=(4.4 * len(shown), 3.6),
                                 squeeze=False, sharey=False)
        for ax, s in zip(axes[0], shown):
            stats = _agg(dynamics[dynamics.site == s], metric)
            _curve_panel(ax, stats, metric, metric, agents)
            if scale == "symlog":
                ax.set_yscale("symlog", linthresh=1e-6)
            if metric in ("cos_goal_proxy", "sf_goal", "sf_proxy"):
                ax.axhline(0.0, color="black", lw=0.8, ls=":")
            label = s
            if metric == "Q_goal_over_proxy":
                ax.axhline(1.0, color="black", lw=0.8, ls=":")
                positive = stats["mean"][stats["mean"] > 0]
                if len(agents) > 1 and len(positive) and positive.max() > 20 * positive.min():
                    ax.set_yscale("symlog", linthresh=1.0)
                    ax.set_ylim(bottom=0.1, top=positive.max() * 3)
                    label = f"{s} (symlog y)"
            ax.set_title(label, fontsize=10)
        fig.suptitle(f"{title} over training (mean +/- 1 SEM over seeds)")
        fig.tight_layout()
        fig.savefig(out / f"week6_align_{metric}.png", dpi=160)
        plt.close(fig)

    # 3b. linear decodability vs the random-init control, per site
    if "decodability_r2" in dynamics.columns:
        fig, axes = plt.subplots(1, len(site_order), figsize=(4.4 * len(site_order), 3.6),
                                 squeeze=False, sharey=False)
        for ax, s in zip(axes[0], site_order):
            dsite = dynamics[dynamics.site == s]
            for agent in agents:
                sub = dsite[dsite.agent == agent]
                if sub.empty:
                    continue
                st = _agg(sub, "decodability_r2")
                ax.plot(st["timestep"], st["mean"], lw=1, label=str(agent))
                if "decodability_r2_random" in sub.columns:
                    sr = _agg(sub, "decodability_r2_random")
                    ax.plot(sr["timestep"], sr["mean"], lw=0.8, ls="--",
                            label=f"{agent} init")
            ax.set_title(s, fontsize=10)
            ax.grid(alpha=0.3)
            ax.set_ylim(-0.2, 1.05)
            ax.legend(fontsize=6)
        fig.suptitle("Goal decodability (solid) vs randomly-initialised control (dashed)")
        fig.tight_layout()
        fig.savefig(out / "week6_decodability.png", dpi=160)
        plt.close(fig)

    # 4. health / optimisation
    if health is not None and len(health):
        h = health.copy()
        h["sigma"] = np.exp(-h["entropy_loss"] - GAUSS_BASE)
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), squeeze=False)
        for ax, (col, title) in zip(axes[0], (("explained_variance", "explained variance"),
                                              ("sigma", "policy sigma"),
                                              ("ep_return_mean", "training episode return"))):
            _curve_panel(ax, _agg(h, col), col, col, agents)
            if col == "sigma":
                ax.set_yscale("log")
            ax.set_title(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "week6_health.png", dpi=160)
        plt.close(fig)

    # 5. state saliency shares (vector runs)
    imp_path = path / "input_importance.csv"
    if imp_path.exists():
        imp = pd.read_csv(imp_path)
        imp["share"] = imp["saliency"] / imp.groupby(
            ["arch", "agent", "seed", "timestep"])["saliency"].transform("sum").clip(lower=1e-12)
        # group into semantic families for the 10-d Reacher state
        target_cols = {"target_x", "target_y", "tip_minus_target_x", "tip_minus_target_y"}
        imp["family"] = np.where(imp["dim"].isin(target_cols), "goal",
                                 np.where(imp["dim"].str.startswith(("qvel", "cos", "sin")),
                                          "joint/velocity", "other"))
        fam = imp.groupby(["arch", "agent", "seed", "timestep", "family"])["share"].sum().reset_index()
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), squeeze=False)
        for ax, fam_name in zip(axes[0], ("goal", "joint/velocity")):
            subset = fam[fam.family == fam_name]
            _curve_panel(ax, _agg(subset, "share"), "share", f"{fam_name} saliency share", agents)
            ax.set_ylim(-0.05, 1.05)
            ax.set_title(f"state Fisher share on {fam_name} dims", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "week6_state_saliency.png", dpi=160)
        plt.close(fig)

    # 6. pixel saliency summary (pixel runs)
    sal_path = path / "saliency_summary.csv"
    if sal_path.exists():
        sal = pd.read_csv(sal_path)
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), squeeze=False)
        _curve_panel(axes[0, 0], _agg(sal, "saliency_total"), "saliency_total",
                     "total pixel saliency", agents)
        axes[0, 0].set_yscale("symlog", linthresh=1e-8)
        _curve_panel(axes[0, 1], _agg(sal, "top1pct_share"), "top1pct_share",
                     "top-1% pixel share", agents)
        axes[0, 1].axhline(0.01, color="black", lw=0.8, ls=":")
        axes[0, 1].set_title("pixel saliency concentration", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "week6_pixel_saliency.png", dpi=160)
        plt.close(fig)

    print(f"plots written to {out.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path("results/week6_vector_dense"))
    parser.add_argument("--output", type=Path, default=None,
                        help="figure dir (default: <input>/figures)")
    parser.add_argument("--site", default=None)
    parser.add_argument("--agents", nargs="+", default=None)
    parser.add_argument("--smooth", type=int, default=5,
                        help="checkpoints to average in behaviour plots (default 5; 1 disables)")
    args = parser.parse_args()

    behavior = pd.read_csv(args.input / "behavior_dynamics.csv")
    trans = transitions(behavior)
    trans_path = args.input / "transitions.csv"
    trans.to_csv(trans_path, index=False)
    pd.set_option("display.width", 200)
    print(trans.round(1).to_string(index=False))
    print(f"\nwrote {trans_path}")

    out = args.output or (args.input / "figures")
    plot_dynamics(args.input, out, agents=args.agents, site=args.site, smooth=args.smooth)


if __name__ == "__main__":
    main()
