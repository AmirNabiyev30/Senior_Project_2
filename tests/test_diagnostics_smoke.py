"""End-to-end smoke tests for the training-time diagnostics (MLP and CNN paths).

Run: python -m pytest tests/test_diagnostics_smoke.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "experiments"))

from stable_baselines3 import PPO  # noqa: E402

from training_diagnostics import (  # noqa: E402
    BEHAVIOR_FIELDS, GEOMETRY_FIELDS, HEALTH_FIELDS, SALIENCY_FIELDS, SALIENCY_SUMMARY_FIELDS,
    TrainingDynamicsCallback, write_header,
)


def run_callback(tmp_path: Path, factory, arch: str, policy_name: str, policy_kwargs: dict,
                 steps: int = 2):
    for name, fields in (("training_dynamics.csv", GEOMETRY_FIELDS),
                         ("behavior_dynamics.csv", BEHAVIOR_FIELDS),
                         ("train_health.csv", HEALTH_FIELDS),
                         ("input_importance.csv", SALIENCY_FIELDS),
                         ("saliency_summary.csv", SALIENCY_SUMMARY_FIELDS)):
        write_header(tmp_path / name, fields)
    env = factory(target_mode="narrow")
    callback = TrainingDynamicsCallback(
        agent="narrow", seed=0, output=tmp_path, task_factory=factory, every=1,
        n_conflict_states=3, probe_states=8, eval_episodes=1, conditions=("in_dist",),
        arch=arch, policy_name=policy_name, policy_kwargs=policy_kwargs,
        eval_env_factory=factory if arch == "cnn" else None, verbose=0,
    )
    try:
        model = PPO(policy_name, env, seed=0, device="cpu", verbose=0,
                    policy_kwargs=policy_kwargs, n_steps=8, batch_size=8, n_epochs=1)
        model.learn(total_timesteps=steps, callback=callback)
    finally:
        env.close()


def test_mlp_diagnostics_write_per_dimension_saliency(tmp_path):
    from reacher_goal_experiment import ReacherTask

    run_callback(tmp_path, ReacherTask, "mlp", "MlpPolicy", {})

    dynamics = pd.read_csv(tmp_path / "training_dynamics.csv")
    assert set(dynamics["site"]) == {"h_penult", "h_latent"}
    assert (dynamics["arch"] == "mlp").all()
    assert dynamics["decodability_r2"].notna().all()

    importance = pd.read_csv(tmp_path / "input_importance.csv")
    assert len(importance) == 10 * dynamics["timestep"].nunique()
    assert (importance["arch"] == "mlp").all()

    behavior = pd.read_csv(tmp_path / "behavior_dynamics.csv")
    assert (behavior["arch"] == "mlp").all() and len(behavior) > 0
    health = pd.read_csv(tmp_path / "train_health.csv")
    assert {"arch", "approx_kl", "explained_variance"}.issubset(health.columns)


def test_cnn_diagnostics_write_trunk_site_and_saliency_maps(tmp_path):
    from reacher_pixels import make_pixel_env

    def factory(**kwargs):
        return make_pixel_env(size=64, n_stack=1, **kwargs)

    policy_kwargs = dict(net_arch=[8, 8], features_extractor_kwargs=dict(features_dim=16))
    run_callback(tmp_path, factory, "cnn", "CnnPolicy", policy_kwargs)

    dynamics = pd.read_csv(tmp_path / "training_dynamics.csv")
    assert set(dynamics["site"]) == {"h_trunk", "h_penult", "h_latent"}
    assert (dynamics["arch"] == "cnn").all()
    assert dynamics["decodability_r2"].notna().all()

    summary = pd.read_csv(tmp_path / "saliency_summary.csv")
    assert len(summary) == dynamics["timestep"].nunique()
    assert summary["top1pct_share"].between(0.0, 1.0).all()
    assert list((tmp_path / "saliency").glob("cnn_narrow_seed0_t*.png")), "no saliency heatmap"
    # Pixel policies must not write one CSV row per observation coordinate.
    assert not (tmp_path / "input_importance.csv").read_text().strip().count("\n")


def test_ensure_header_appends_without_truncating_but_creates_missing_files(tmp_path):
    from week5_reacher_dynamics import ensure_header

    existing = tmp_path / "training_dynamics.csv"
    existing.write_text("arch,agent\ncnn,narrow\n")
    ensure_header(existing, ["arch", "agent"], append=True)
    assert existing.read_text() == "arch,agent\ncnn,narrow\n"

    missing = tmp_path / "input_importance.csv"
    ensure_header(missing, ["arch", "agent"], append=True)
    assert missing.read_text().strip() == "arch,agent"

    ensure_header(existing, ["arch"], append=False)
    assert existing.read_text().strip() == "arch"


def test_diagnostic_schedule_uses_environment_steps():
    """With n_envs > 1, n_calls advances n_envs times per env step; every must not."""
    from training_diagnostics import next_diagnostic_timestep

    assert next_diagnostic_timestep(0, 16) == 16
    assert next_diagnostic_timestep(16, 16) == 32
    assert next_diagnostic_timestep(17, 16) == 32
    # A 120k env-step budget is reached after 7.5k vector steps with 16 envs,
    # so the checkpoints stay 120k *environment* steps apart.
    assert next_diagnostic_timestep(0, 120_000) == 120_000
    assert next_diagnostic_timestep(16 * 7_500 - 16, 120_000) == 120_000
    assert next_diagnostic_timestep(120_000, 120_000) == 240_000
