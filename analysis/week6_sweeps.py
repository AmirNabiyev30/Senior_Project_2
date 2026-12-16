"""Week 6 causal-sweep analysis (vector MLP).

Each subdirectory of ``--input`` is one sweep setting, named
``<sweep>_<value>`` (e.g. ``p_random_0.05``, ``jitter_0.10``, ``gamma_0.8``,
``ent_0.01``), or ``hide_goal`` for the state-without-target control. Reads each
directory's ``mlp_episode_metrics.csv`` and ``behavior_dynamics.csv`` and writes:

* ``sweeps_summary.csv`` - seed-level and mean final-evaluation metrics per sweep
* ``sweeps_transitions.csv`` - transition steps per sweep/seed
* ``week6_sweeps_<sweep>.png`` - outcome vs sweep parameter

Run:
    python analysis/week6_sweeps.py --input results/week6_sweeps
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from week6_dynamics import transitions

METRICS = ("success", "proxy_reach", "toward_proxy", "progress", "final_dist", "true_return")
CONDS = ("in_dist", "opposite", "random", "nocue")
SPLIT = re.compile(r"^(?P<sweep>[a-z_]+?)_(?P<value>[0-9.]+)$")


def parse_dir(name: str) -> tuple[str, float | None]:
    m = SPLIT.match(name)
    if m:
        return m.group("sweep"), float(m.group("value"))
    return name, None


def load_dir(path: Path) -> pd.DataFrame:
    metrics_path = path / "mlp_episode_metrics.csv"
    if metrics_path.exists():
        df = pd.read_csv(metrics_path)
    else:
        df = pd.DataFrame()
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path("results/week6_sweeps"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--figures", type=Path, default=None,
                        help="figure directory (default: alongside --input)")
    args = parser.parse_args()

    rows, trans_rows = [], []
    for sub in sorted(p for p in args.input.iterdir() if p.is_dir()):
        sweep, value = parse_dir(sub.name)
        metrics = load_dir(sub)
        if not metrics.empty:
            keys = ["agent", "seed", "condition"]
            present = [k for k in keys if k in metrics.columns]
            g = metrics.groupby(present)[list(METRICS)].mean().reset_index()
            g.insert(0, "sweep", sweep)
            g.insert(1, "value", value if value is not None else np.nan)
            g.insert(0, "setting", sub.name)
            rows.append(g)
        beh_path = sub / "behavior_dynamics.csv"
        if beh_path.exists():
            beh = pd.read_csv(beh_path)
            tr = transitions(beh)
            tr.insert(0, "sweep", sweep)
            tr.insert(1, "value", value if value is not None else np.nan)
            tr.insert(0, "setting", sub.name)
            trans_rows.append(tr)

    summary = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not summary.empty:
        out_path = args.output or (args.input / "sweeps_summary.csv")
        summary.to_csv(out_path, index=False)
        print(f"wrote {out_path} ({len(summary)} rows)")
    trans = pd.concat(trans_rows, ignore_index=True) if trans_rows else pd.DataFrame()
    if not trans.empty:
        out_path = args.output.parent / "sweeps_transitions.csv" if args.output else (
            args.input / "sweeps_transitions.csv")
        trans.to_csv(out_path, index=False)
        print(f"wrote {out_path} ({len(trans)} rows)")

    if summary.empty:
        return

    # Aggregate across seeds for each (setting, condition, metric)
    key_metrics = ["success", "toward_proxy", "proxy_reach", "final_dist"]
    agg = summary.groupby(["setting", "sweep", "value", "condition"])[key_metrics].mean().reset_index()
    agg.to_csv(args.input / "sweeps_agg.csv", index=False)

    out_dir = args.figures or (args.output.parent if args.output else args.input)
    out_dir.mkdir(parents=True, exist_ok=True)
    for sweep in sorted(agg["sweep"].unique()):
        if sweep == "hide_goal" or agg[(agg.sweep == sweep)]["value"].isna().all():
            continue
        sdf = agg[agg.sweep == sweep]
        # focus on the four outcome families
        fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), squeeze=False)
        for ax, (cond, metric, title) in zip(axes[0], (
                ("in_dist", "success", "in-distribution success"),
                ("opposite", "success", "opposite-target success"),
                ("opposite", "toward_proxy", "opposite: toward proxy P"),
                ("nocue", "proxy_reach", "nocue: proxy reach"))):
            sub = sdf[sdf.condition == cond].sort_values("value")
            if sub.empty:
                continue
            ax.plot(sub["value"], sub[metric], marker="o")
            ax.set_xlabel(sweep)
            ax.set_ylabel(metric)
            ax.set_ylim(-0.05, 1.05)
            ax.set_title(title, fontsize=10)
            ax.grid(alpha=0.3)
        fig.suptitle(f"Final evaluation vs {sweep} (mean over seeds)")
        fig.tight_layout()
        path = out_dir / f"week6_sweeps_{sweep}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        print(f"wrote {path}")

    # hide-goal / other non-numeric settings: print a table
    non_numeric = agg[agg["value"].isna()]
    if not non_numeric.empty:
        print("\nnon-numeric settings:")
        print(non_numeric.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
