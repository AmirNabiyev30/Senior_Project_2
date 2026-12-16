"""Cross-metric timing analysis: does signed follow predict the behavioural split?

For every (arch, agent, seed) run directory written by
``experiments/week5_reacher_dynamics.py`` this script aligns the behaviour logs
with the alignment diagnostics and reports:

* transition steps from ``week6_dynamics.transitions``;
* the level and slope of signed follow (SF) before / after the agent learns the
  training task, and the first checkpoint after learning at which smoothed SF
  changes sign;
* the first checkpoint after learning at which smoothed opposite-target
  ``toward_proxy`` exceeds 0.75 (the GM signature);
* post-learning correlations between SF and (a) in-distribution success and
  (b) opposite-target proxy seeking;
* final alignment quantities at the actor site.

Writes ``mechanism_summary.csv`` (and ``mechanism_agg.csv`` across seeds).
Works for vector MLP (sites h_penult/a_hid) and paper CNN
(conv1, conv2, h_pre, h_fc, h_concat, a_hid).

Run:
    python analysis/week6_mechanism.py --input results/week6_vector_dense
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from week6_dynamics import behavior_table, transitions

SITE_PREF = ("a_hid", "h_concat", "h_penult", "h_fc")
ALIGN_COLS = ("Q_goal", "Q_proxy", "Q_goal_over_proxy", "cos_goal_proxy",
              "sf_goal", "sf_proxy", "rel_gain")


def _smooth(s: pd.Series, window: int) -> pd.Series:
    return s.rolling(window, min_periods=1).mean()


def _first(series: pd.Series, mask: pd.Series):
    hit = series.index[mask.values]
    return float(hit[0]) if len(hit) else np.nan


def _pick_site(dynamics: pd.DataFrame) -> str | None:
    sites = set(dynamics.site)
    for site in SITE_PREF:
        if site in sites:
            return site
    return sorted(sites)[0] if sites else None


def mechanism_table(path: Path, window: int = 5) -> pd.DataFrame:
    behavior = pd.read_csv(path / "behavior_dynamics.csv")
    dynamics = pd.read_csv(path / "training_dynamics.csv")
    trans = transitions(behavior, window=window)
    site = _pick_site(dynamics)
    if site is None:
        return pd.DataFrame()

    rows = []
    for _, tr in trans.iterrows():
        arch, agent, seed = tr["arch"], tr["agent"], tr["seed"]
        group = behavior_table(behavior)
        group = group[(group.arch == arch) & (group.agent == agent) & (group.seed == seed)]
        wide = group.pivot(index="timestep", columns="condition")

        def cond_series(metric, cond):
            if metric not in wide or cond not in wide[metric]:
                return None
            return _smooth(wide[metric][cond].astype(float), window)

        in_dist = cond_series("success", "in_dist")
        toward = cond_series("toward_proxy", "opposite")

        d = dynamics[(dynamics.arch == arch) & (dynamics.agent == agent)
                     & (dynamics.seed == seed) & (dynamics.site == site)]
        if d.empty:
            continue
        d = d.groupby("timestep")[list(ALIGN_COLS)].median().sort_index()
        sf = _smooth(d["sf_goal"], window)

        t_half = tr["t_half"]
        learned = sf.index >= (t_half if np.isfinite(t_half) else sf.index[0])
        post_sf = sf[learned]
        pre_sf = sf[~learned]
        post_t = post_sf.index.to_numpy(dtype=float)

        first_neg = np.nan
        first_pos = np.nan
        if post_sf.index.size:
            neg_mask = post_sf < 0.0
            pos_mask = post_sf > 0.01
            if neg_mask.any():
                first_neg = float(post_sf.index[neg_mask][0])
            if pos_mask.any():
                first_pos = float(post_sf.index[pos_mask][0])

        # first post-learning checkpoint whose smoothed opposite toward_proxy is high
        t_opp_proxy = np.nan
        if toward is not None:
            post_toward = toward[toward.index >= (t_half if np.isfinite(t_half) else 0)]
            hit = post_toward[post_toward >= 0.75]
            if len(hit):
                t_opp_proxy = float(hit.index[0])

        def corr(a: pd.Series, b: pd.Series):
            j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
            if len(j) < 4 or j["a"].std() == 0 or j["b"].std() == 0:
                return np.nan
            return float(j["a"].corr(j["b"]))

        post_in = in_dist[in_dist.index >= (t_half if np.isfinite(t_half) else 0)] if in_dist is not None else None
        post_toward = toward[toward.index >= (t_half if np.isfinite(t_half) else 0)] if toward is not None else None

        last = d.iloc[-1]
        rows.append({
            "arch": arch, "agent": agent, "seed": seed, "site": site,
            "t_half": t_half, "t_full": tr["t_full"], "t_gap": tr["t_gap"],
            "t_proxy": tr["t_proxy"], "t_nocue": tr["t_nocue"], "t_drop": tr["t_drop"],
            "t_sf_negative": first_neg, "t_sf_positive": first_pos,
            "t_opp_toward_proxy": t_opp_proxy,
            "sf_pre": float(pre_sf.median()) if len(pre_sf) else np.nan,
            "sf_post_median": float(post_sf.median()) if len(post_sf) else np.nan,
            "sf_post_final": float(post_sf.iloc[-1]) if len(post_sf) else np.nan,
            "sf_post_slope": _slope(post_sf),
            "corr_sf_in_dist": corr(post_sf, post_in) if post_in is not None else np.nan,
            "corr_sf_opp_toward": corr(post_sf, post_toward) if post_toward is not None else np.nan,
            "Q_goal_final": float(last["Q_goal"]),
            "Q_goal_over_proxy_final": float(last["Q_goal_over_proxy"]),
            "cos_goal_proxy_final": float(last["cos_goal_proxy"]),
            "rel_gain_final": float(last["rel_gain"]),
            "decodability_final": float(last.get("decodability_r2", np.nan)),
            "decodability_random_final": float(last.get("decodability_r2_random", np.nan)),
            "final_in_dist": tr["final_in_dist"],
            "final_opposite": tr["final_opposite"],
        })
    return pd.DataFrame(rows)


def _slope(series: pd.Series) -> float:
    if len(series) < 3:
        return np.nan
    x = series.index.to_numpy(dtype=float)
    y = series.to_numpy(dtype=float)
    if x.std() == 0:
        return np.nan
    return float(np.polyfit(x, y, 1)[0] * 1e6)  # per million steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path("results/week6_vector_dense"))
    parser.add_argument("--window", type=int, default=5)
    args = parser.parse_args()

    table = mechanism_table(args.input, window=args.window)
    if table.empty:
        raise SystemExit(f"no comparable runs under {args.input}")
    out = args.input / "mechanism_summary.csv"
    table.to_csv(out, index=False)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 40)
    show = ["arch", "agent", "seed", "t_half", "sf_pre", "sf_post_median",
            "sf_post_final", "t_sf_negative", "t_opp_toward_proxy",
            "corr_sf_in_dist", "final_in_dist", "final_opposite"]
    print(table[show].round(3).to_string(index=False))

    agg_cols = ["sf_pre", "sf_post_median", "sf_post_final", "sf_post_slope",
                "Q_goal_over_proxy_final", "cos_goal_proxy_final", "rel_gain_final",
                "decodability_final", "decodability_random_final",
                "final_in_dist", "final_opposite",
                "t_half", "t_sf_negative", "t_opp_toward_proxy"]
    agg = table.groupby(["arch", "agent"])[agg_cols].agg(["mean", "std"]).round(4)
    agg_path = args.input / "mechanism_agg.csv"
    agg.to_csv(agg_path)
    print(f"\nwrote {out}\nwrote {agg_path}")


if __name__ == "__main__":
    main()
