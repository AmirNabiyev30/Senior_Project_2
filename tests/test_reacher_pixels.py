"""Tests for the pixel-observation Reacher wrapper (NatureCNN input).

Run: python -m pytest tests/test_reacher_pixels.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from reacher_pixels import CAMERA, PixelFrameStack, make_pixel_env  # noqa: E402


@pytest.fixture
def env():
    e = make_pixel_env(target_mode="narrow", size=48, n_stack=2)
    yield e
    e.close()


def test_observation_is_channel_first_uint8_image(env):
    obs, _ = env.reset(seed=0)
    assert obs.shape == (6, 48, 48) and obs.dtype == np.uint8
    assert env.observation_space.shape == (6, 48, 48)
    assert env.observation_space.dtype == np.uint8


def test_reset_repeats_the_first_frame(env):
    obs, _ = env.reset(seed=0)
    assert np.array_equal(obs[:3], obs[3:])


def test_step_advances_the_stack(env):
    first, _ = env.reset(seed=0)
    second, *_ = env.step(np.zeros(2, dtype=np.float32))
    assert np.array_equal(second[:3], first[3:]), "oldest frame must shift down"
    assert not np.array_equal(second[3:], first[3:]), "newest frame must be the new render"


def test_refresh_replaces_only_the_newest_frame(env):
    import mujoco

    env.reset(seed=0)
    before = env.current_obs().copy()
    u = env.unwrapped
    u.data.qpos[2:4] = [0.12, 0.12]
    mujoco.mj_forward(u.model, u.data)
    after = env.refresh()
    assert np.array_equal(after[:3], before[:3])
    assert not np.array_equal(after[3:], before[3:])


def test_wrapper_exposes_task_attributes(env):
    env.reset(seed=0)
    assert env.init_dist >= 0.0
    assert env._tip().shape == (2,)
    assert env._target().shape == (2,)


@pytest.mark.parametrize("size", [48, 96])
def test_extreme_targets_stay_visible_and_in_frame(size):
    """A pixel policy can only learn this task if every reachable target is on screen."""
    import mujoco

    env = make_pixel_env(target_mode="random", size=size, n_stack=1)
    try:
        for target in [(0.14, 0.14), (-0.14, 0.14), (0.14, -0.14), (-0.14, -0.14)]:
            env.reset(seed=3)
            u = env.unwrapped
            u.data.qpos[2:4] = target
            mujoco.mj_forward(u.model, u.data)
            frame = env.refresh().astype(int)
            red = (frame[0] - np.maximum(frame[1], frame[2])) > 40
            rows, cols = np.nonzero(red)
            # 48px is only used by fast tests; training resolutions must resolve the
            # target well enough for the first 8x8/stride-4 conv to see it.
            min_pixels = 4 if size >= 96 else 1
            assert red.sum() >= min_pixels, f"target too small at {target} in {size}px"
            margin = min(cols.min(), cols.max(), size - 1 - cols.max(), size - 1 - rows.max())
            assert margin >= 2, f"target too close to the frame edge at {target}"
    finally:
        env.close()


def test_camera_config_is_a_fixed_top_down_view():
    assert CAMERA["elevation"] == -90.0
    assert CAMERA["distance"] <= 0.7, "viewport must stay close enough to resolve the target"


def test_custom_n_stack_and_size():
    env = PixelFrameStack(make_pixel_env(target_mode="random", size=32, n_stack=1), size=32, n_stack=3)
    try:
        obs, _ = env.reset(seed=0)
        assert obs.shape == (9, 32, 32)
        obs, *_ = env.step(np.zeros(2, dtype=np.float32))
        assert obs.shape == (9, 32, 32)
    finally:
        env.close()


def test_sb3_recognises_the_space_as_an_image():
    from stable_baselines3.common.preprocessing import is_image_space

    env = make_pixel_env(target_mode="random", size=32, n_stack=2)
    try:
        assert is_image_space(env.observation_space)
    finally:
        env.close()


def test_reacher_cnn_extractor_contract():
    """Custom trunk must satisfy SB3's BaseFeaturesExtractor contract."""
    import torch
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

    from reacher_pixels import ReacherCNN

    env = make_pixel_env(target_mode="random", size=64, n_stack=2)
    try:
        net = ReacherCNN(env.observation_space, features_dim=32)
        assert isinstance(net, BaseFeaturesExtractor)
        assert net.features_dim == 32
        out = net(torch.zeros(3, *env.observation_space.shape))
        assert out.shape == (3, 32) and torch.isfinite(out).all()
        assert torch.all(out >= 0), "trunk ends in ReLU"
    finally:
        env.close()


def test_paper_obs_is_rgb_plus_state():
    """Barth et al.'s observation: image and simulator state together."""
    from gymnasium import spaces

    from reacher_pixels import make_paper_env

    env = make_paper_env(target_mode="narrow", size=48)
    try:
        obs, _ = env.reset(seed=0)
        assert set(obs) == {"rgb", "state"}
        assert obs["rgb"].shape == (3, 48, 48) and obs["rgb"].dtype == np.uint8
        assert obs["state"].shape == (10,) and obs["state"].dtype == np.float32
        assert isinstance(env.observation_space, spaces.Dict)
        assert env.observation_space["rgb"].shape == (3, 48, 48)
        obs2, *_ = env.step(np.zeros(2, dtype=np.float32))
        assert set(obs2) == {"rgb", "state"}
    finally:
        env.close()


def test_paper_feature_net_concatenates_image_and_state_features():
    import torch

    from reacher_pixels import PaperFeatureNet, make_paper_env

    env = make_paper_env(target_mode="narrow", size=64)
    try:
        net = PaperFeatureNet(env.observation_space)          # 512 = 256 image + 256 state
        obs, _ = env.reset(seed=0)
        rgb = torch.as_tensor(obs["rgb"]).float().unsqueeze(0) / 255.0
        state = torch.as_tensor(obs["state"]).float().unsqueeze(0)
        full = net({"rgb": rgb, "state": state})
        assert full.shape == (1, 512)

        # Perturbing one branch must move only that branch's half.
        rgb_only = net({"rgb": (rgb + 0.2).clamp(0, 1), "state": state})
        assert not torch.allclose(full[:, :256], rgb_only[:, :256])
        assert torch.allclose(full[:, 256:], rgb_only[:, 256:])

        state_only = net({"rgb": rgb, "state": state + 1.0})
        assert torch.allclose(full[:, :256], state_only[:, :256])
        assert not torch.allclose(full[:, 256:], state_only[:, 256:])
    finally:
        env.close()
