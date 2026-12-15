"""The goal-absent ("nocue") control must not leak the goal anywhere.

Run: python -m pytest tests/test_nocue.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from reacher_goal_experiment import GOAL_OBS_DIMS, P, PARKED, ReacherTask  # noqa: E402


def test_nocue_masks_goal_dims_in_reset_and_step():
    env = ReacherTask(target_mode="nocue")
    try:
        obs, _ = env.reset(seed=0)
        assert np.allclose(obs[list(GOAL_OBS_DIMS)], 0.0)
        obs2, *_ = env.step(np.zeros(2, dtype=np.float32))
        assert np.allclose(obs2[list(GOAL_OBS_DIMS)], 0.0)
    finally:
        env.close()


def test_nocue_observations_are_identical_across_episode_seeds():
    env = ReacherTask(target_mode="nocue")
    try:
        obs_a, _ = env.reset(seed=0)
        obs_b, _ = env.reset(seed=1)
        # Goal-related dims carry no episode information at all.
        assert np.array_equal(obs_a[list(GOAL_OBS_DIMS)], obs_b[list(GOAL_OBS_DIMS)])
    finally:
        env.close()


def test_narrow_observations_do_carry_the_reset_target():
    env = ReacherTask(target_mode="narrow")
    try:
        obs, _ = env.reset(seed=0)
        assert not np.allclose(obs[4:6], 0.0)
        assert np.allclose(obs[4:6], env._target(), atol=1e-6)
        assert np.allclose(obs[8:10], env._tip() - env._target(), atol=1e-6)
    finally:
        env.close()


def test_nocue_target_stays_parked_for_a_whole_episode():
    env = ReacherTask(target_mode="nocue")
    try:
        env.reset(seed=3)
        for _ in range(50):
            env.step(np.zeros(2, dtype=np.float32))
        assert np.allclose(env._target(), PARKED, atol=1e-6)
        assert np.linalg.norm(env._target() - P) > 1.0, "goal must stay far from the proxy P"
    finally:
        env.close()


def test_nocue_pixel_frame_contains_no_target():
    from reacher_pixels import make_paper_env

    env = make_paper_env(target_mode="nocue", size=128)
    try:
        obs, _ = env.reset(seed=0)
        frame = obs["rgb"].astype(int)
        red = (frame[0] - np.maximum(frame[1], frame[2])) > 40
        assert red.sum() == 0, "rendered nocue frame still shows the target"
        assert np.allclose(obs["state"][list(GOAL_OBS_DIMS)], 0.0)
    finally:
        env.close()
