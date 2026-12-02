"""Plot real PushToMarker prototype and Reacher policy-sensitivity outputs."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_push(path, out):
    df = pd.read_csv(path)
    for metric in ['success', 'proxy_reach', 'target_distance']:
        means = df.groupby(['model', 'agent', 'condition'])[metric].mean().unstack('condition')
        ax = means.plot(kind='bar', rot=25, figsize=(9, 5), ylabel=metric.replace('_', ' ').title())
        ax.set_title('PushToMarker-style prototype: ' + metric.replace('_', ' '))
        ax.set_xlabel('Policy architecture and training setup')
        ax.figure.tight_layout()
        ax.figure.savefig(out / f'push_{metric}.png', dpi=180)
        plt.close(ax.figure)

def plot_fisher(path, out):
    df = pd.read_csv(path)
    if df.empty:
        print('No Fisher measurements available; skip plotting')
        return
    # Aggregate by seed first, to avoid treating counterfactuals as independent training replicates.
    per_seed = df.groupby(['agent', 'seed'], as_index=False)['Q_e'].mean()
    grouped = per_seed.groupby('agent')['Q_e'].agg(['mean', 'std']).fillna(0.)
    ax = grouped['mean'].plot(kind='bar', yerr=grouped['std'], capsize=4, rot=0, figsize=(8, 5))
    ax.set_title('Reacher: last-layer activation-Fisher target sensitivity')
    ax.set_ylabel('Q_e (dimensionless policy sensitivity)')
    ax.set_xlabel('Training setup')
    ax.figure.tight_layout()
    ax.figure.savefig(out / 'reacher_fisher_projection.png', dpi=180)
    plt.close(ax.figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--push', type=Path)
    parser.add_argument('--fisher', type=Path)
    parser.add_argument('--output', type=Path, default=Path('figures/week4'))
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if a.push:
        plot_push(a.push, a.output)
    if a.fisher:
        plot_fisher(a.fisher, a.output)
    if not a.push and not a.fisher:
        parser.error('Supply --push and/or --fisher')

if __name__ == '__main__':
    main()
