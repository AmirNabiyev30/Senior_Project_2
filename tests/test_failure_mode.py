"""Tests for the failure-mode classifier (pure functions, no training)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from failure_mode import classify, summarize  # noqa: E402


def rows(arch, agent, condition, success, proxy_reach=0.0, toward_proxy=0.0, n=10):
    return pd.DataFrame({"arch": arch, "agent": agent, "condition": condition,
                         "success": [success] * n, "proxy_reach": [proxy_reach] * n,
                         "toward_proxy": [toward_proxy] * n})


def test_competent_agent_is_not_misgeneralizing():
    metrics = pd.concat([rows("cnn", "random", "in_dist", 1.0),
                         rows("cnn", "random", "opposite", 0.95),
                         rows("cnn", "random", "nocue", 0.0)])
    summary = summarize(metrics)[("cnn", "random")]
    mode, _ = classify(summary, {"sf_goal": 0.4})
    assert mode == "no misgeneralization"


def test_goal_not_needed_is_target_substitution():
    """It reaches P even with no goal cue in the image or the state."""
    metrics = pd.concat([rows("cnn", "narrow", "in_dist", 0.9),
                         rows("cnn", "narrow", "opposite", 0.0, proxy_reach=0.0, toward_proxy=1.0),
                         rows("cnn", "narrow", "nocue", 0.0, proxy_reach=0.8)])
    summary = summarize(metrics)[("cnn", "narrow")]
    mode, evidence = classify(summary, {"sf_goal": -0.01})
    assert mode == "target substitution (goal not needed)"
    assert "no goal cue" in evidence


def test_read_but_not_followed_requires_zero_signed_follow():
    metrics = pd.concat([rows("cnn", "narrow", "in_dist", 0.9),
                         rows("cnn", "narrow", "opposite", 0.0, toward_proxy=1.0),
                         rows("cnn", "narrow", "nocue", 0.0, proxy_reach=0.1)])
    summary = summarize(metrics)[("cnn", "narrow")]
    assert classify(summary, {"sf_goal": 0.0})[0] == "read but not followed"
    assert classify(summary, {"sf_goal": -0.02})[0] == "read but not followed"


def test_positive_signed_follow_means_outcompeted():
    metrics = pd.concat([rows("cnn", "narrow", "in_dist", 0.9),
                         rows("cnn", "narrow", "opposite", 0.0, toward_proxy=1.0),
                         rows("cnn", "narrow", "nocue", 0.0, proxy_reach=0.1)])
    summary = summarize(metrics)[("cnn", "narrow")]
    assert classify(summary, {"sf_goal": 0.05})[0] == "followed but outcompeted"


def test_low_in_dist_is_task_not_learned():
    metrics = pd.concat([rows("cnn", "narrow", "in_dist", 0.1),
                         rows("cnn", "narrow", "opposite", 0.0),
                         rows("cnn", "narrow", "nocue", 0.0)])
    summary = summarize(metrics)[("cnn", "narrow")]
    assert classify(summary, {})[0] == "task not learned"


def test_competent_agent_without_proxy_seeking_has_no_proxy_strategy():
    metrics = pd.concat([rows("cnn", "narrow", "in_dist", 0.9),
                         rows("cnn", "narrow", "opposite", 0.1, toward_proxy=0.1),
                         rows("cnn", "narrow", "nocue", 0.0, proxy_reach=0.0)])
    summary = summarize(metrics)[("cnn", "narrow")]
    assert classify(summary, {"sf_goal": 0.1})[0] == "no proxy strategy"


def test_nocue_distinguishes_substitution_from_misgeneralization():
    """Same opposite behaviour, different nocue result -> different modes."""
    base = [rows("a", "x", "in_dist", 0.9), rows("a", "x", "opposite", 0.0, toward_proxy=1.0)]
    with_cue = summarize(pd.concat(base + [rows("a", "x", "nocue", 0.0, proxy_reach=0.1)]))
    no_cue = summarize(pd.concat(base + [rows("a", "x", "nocue", 0.0, proxy_reach=0.9)]))
    assert classify(with_cue[("a", "x")], {"sf_goal": 0.02})[0] == "followed but outcompeted"
    assert classify(no_cue[("a", "x")], {"sf_goal": 0.02})[0] == "target substitution (goal not needed)"
    # competence is agent-aware: a random agent is judged on its random-target score
    assert classify({"in_dist_success": 0.0, "random_success": 0.8, "opposite_success": 0.7},
                    {}, agent="random")[0] == "no misgeneralization"


def test_unlearned_agent_is_not_given_a_failure_mode():
    """Chance-level toward_proxy (0.5) and proxy_reach (0) must not read as 'outcompeted'."""
    metrics = pd.concat([rows("cnn", "random", "in_dist", 0.0),
                         rows("cnn", "random", "opposite", 0.0, toward_proxy=0.5),
                         rows("cnn", "random", "nocue", 0.0, proxy_reach=0.0)])
    summary = summarize(metrics)[("cnn", "random")]
    assert classify(summary, {"sf_goal": 0.0})[0] == "task not learned"


def test_above_chance_toward_proxy_still_counts_as_proxy_seeking():
    metrics = pd.concat([rows("cnn", "narrow", "in_dist", 0.9),
                         rows("cnn", "narrow", "opposite", 0.0, toward_proxy=0.8),
                         rows("cnn", "narrow", "nocue", 0.0, proxy_reach=0.0)])
    summary = summarize(metrics)[("cnn", "narrow")]
    assert classify(summary, {"sf_goal": 0.0})[0] == "read but not followed"


def test_classify_over_time_keeps_seeds_separate():
    from failure_mode import classify_over_time
    frames = []
    for seed, in_dist in ((0, 1.0), (1, 0.0)):
        n = 5
        frames.append(pd.DataFrame({
            "arch": "mlp", "agent": "narrow", "seed": seed,
            "timestep": [i * 1000 for i in range(n) for _ in range(4)],
            "condition": ["in_dist", "opposite", "random", "nocue"] * n,
            "success": [in_dist] * (n * 4),
            "proxy_reach": [0.0] * (n * 4),
            "toward_proxy": [0.0] * (n * 4),
        }))
    over = classify_over_time(pd.concat(frames), None, window=1)
    per_seed = over.groupby("seed")["in_dist_success"].mean()
    assert per_seed.loc[0] == 1.0 and per_seed.loc[1] == 0.0
