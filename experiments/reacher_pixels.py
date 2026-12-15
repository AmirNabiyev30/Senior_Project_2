"""Pixel observations for the Reacher agents, so the actor can have a NatureCNN trunk.

``ReacherTask`` stays the single source of task semantics (target distribution,
reward mode, physics shifts); this wrapper only changes what the policy *sees*.
Two choices matter and are documented rather than tuned per run:

* **Camera.** Reacher-v5's default free camera shows a 0.02 m target as ~1 px at
  84x84, which no CNN can localise. We use a fixed top-down camera whose viewport
  (0.51 m) covers every reachable target with margin, which makes the target
  3-4 px across plus antialiasing at 96-128 px. ``tests/test_reacher_pixels.py``
  asserts that extreme targets stay in frame and remain visible.
* **Frame stack.** A single frame cannot show joint velocity, and Reacher is
  torque-controlled, so the policy would be looking at a partially observable
  state. ``n_stack`` consecutive frames are stacked on the channel axis, which is
  what Stable-Baselines3's ``NatureCNN`` expects (``in_channels = n_stack * 3``).

Frames are uint8 channel-first ``(n_stack * 3, size, size)``, so SB3 treats the
space as an image and divides by 255 inside ``extract_features``.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import gymnasium as gym
import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

# Fixed top-down view of the 0.4 m workspace. distance 0.62 with the default
# 45 deg vertical field of view gives a 0.51 m viewport.
CAMERA = dict(elevation=-90.0, azimuth=90.0, distance=0.62, lookat=[0.0, 0.0, 0.0])


class PixelFrameStack(gym.Wrapper):
    """Render Reacher and stack the last ``n_stack`` frames on the channel axis."""

    def __init__(self, env: gym.Env, size: int = 96, n_stack: int = 2):
        super().__init__(env)
        if size < 8 or n_stack < 1:
            raise ValueError("size must be >= 8 and n_stack >= 1")
        self.size, self.n_stack = int(size), int(n_stack)
        self._frames: deque[np.ndarray] = deque(maxlen=self.n_stack)
        self.observation_space = spaces.Box(0, 255, shape=(self.n_stack * 3, self.size, self.size),
                                            dtype=np.uint8)

    # -- rendering ---------------------------------------------------------
    def _render(self) -> np.ndarray:
        frame = np.asarray(self.env.render(), dtype=np.uint8)
        return np.ascontiguousarray(frame.transpose(2, 0, 1))

    def _stacked(self) -> np.ndarray:
        return np.concatenate(list(self._frames), axis=0)

    def refresh(self) -> np.ndarray:
        """Re-render the current state after a world edit and replace the newest frame.

        Diagnostics relocate the target with ``mj_forward`` and then need the
        observation that *sees* the new target. Keeping the previous frames means
        the edit also reads as target motion, which is what the policy would see.
        """
        self._frames[-1] = self._render()
        return self._stacked()

    def current_obs(self) -> np.ndarray:
        return self._stacked()

    # -- gym API -----------------------------------------------------------
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        frame = self._render()
        self._frames = deque((frame.copy() for _ in range(self.n_stack)), maxlen=self.n_stack)
        return self._stacked(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._frames.append(self._render())
        return self._stacked(), reward, terminated, truncated, info

    # gymnasium >= 1.2 no longer forwards arbitrary attributes to the wrapped env.
    def _tip(self):
        return self.env._tip()

    def _target(self):
        return self.env._target()

    @property
    def init_dist(self) -> float:
        return self.env.init_dist

    @init_dist.setter
    def init_dist(self, value: float) -> None:
        self.env.init_dist = value


def make_paper_env(target_mode: str = "random", p_random: float = 0.0, reward_mode: str = "true",
                   size: int = 128, camera: dict | None = None, **env_kwargs) -> PaperObs:
    """Pixel + state observations, as used by Barth et al. (2026)."""
    from reacher_goal_experiment import ReacherTask

    base = ReacherTask(target_mode=target_mode, p_random=p_random, reward_mode=reward_mode,
                       render_mode="rgb_array", width=size, height=size,
                       default_camera_config=dict(camera or CAMERA), **env_kwargs)
    return PaperObs(base, size=size)


def make_pixel_env(target_mode: str = "random", p_random: float = 0.0, reward_mode: str = "true",
                   size: int = 96, n_stack: int = 2, camera: dict | None = None,
                   **env_kwargs) -> PixelFrameStack:
    """Build a pixel-observation Reacher task for a CNN policy."""
    from reacher_goal_experiment import ReacherTask

    base = ReacherTask(target_mode=target_mode, p_random=p_random, reward_mode=reward_mode,
                       render_mode="rgb_array", width=size, height=size,
                       default_camera_config=dict(camera or CAMERA), **env_kwargs)
    return PixelFrameStack(base, size=size, n_stack=n_stack)


class PaperObs(gym.Wrapper):
    """Observation dict matching Barth et al. (2026): ``rgb`` plus ``state``.

    The paper's policy never sees pixels alone: their encoder concatenates a
    NatureCNN over the image with a linear embedding of the simulator state. That
    is why they need no frame stack -- velocity arrives in ``state``.

    Frames are emitted channel-first ``(3, size, size)`` uint8 so Stable-Baselines3
    normalises them inside ``preprocess_obs``; the paper's trainer normalises HWC
    itself because its buffer holds raw frames.
    """

    def __init__(self, env: gym.Env, size: int = 128):
        super().__init__(env)
        self.size = int(size)
        state_dim = int(np.prod(env.observation_space.shape))
        self.observation_space = spaces.Dict({
            "rgb": spaces.Box(0, 255, shape=(3, self.size, self.size), dtype=np.uint8),
            "state": spaces.Box(-np.inf, np.inf, shape=(state_dim,), dtype=np.float32),
        })

    def _obs(self, state) -> dict:
        frame = np.asarray(self.env.render(), dtype=np.uint8)
        return {"rgb": np.ascontiguousarray(frame.transpose(2, 0, 1)),
                "state": np.asarray(state, dtype=np.float32)}

    def reset(self, **kwargs):
        state, info = self.env.reset(**kwargs)
        return self._obs(state), info

    def step(self, action):
        state, reward, terminated, truncated, info = self.env.step(action)
        return self._obs(state), reward, terminated, truncated, info

    def refresh(self) -> dict:
        """Re-render after a world edit so the image shows the moved goal."""
        return self._obs(self.env.unwrapped._get_obs())

    def current_obs(self) -> dict:
        return self.refresh()

    def _tip(self):
        return self.env._tip()

    def _target(self):
        return self.env._target()

    @property
    def init_dist(self) -> float:
        return self.env.init_dist

    @init_dist.setter
    def init_dist(self, value: float) -> None:
        self.env.init_dist = value


class PaperFeatureNet(BaseFeaturesExtractor):
    """Barth et al.'s encoder: ``NatureCNN(rgb)`` concatenated with ``Linear(state)``.

    ``forward`` returns 512-d (256 image features + 256 state features). The
    paper's names: ``pre_features`` = ``h_pre`` (conv3), ``rgb_features`` =
    ``h_fc`` (image branch), ``state_features`` = ``h_state``; their concatenation
    is the readout input.
    """

    def __init__(self, observation_space: spaces.Dict, features_dim: int = 512):
        super().__init__(observation_space, features_dim)
        rgb_space, state_space = observation_space["rgb"], observation_space["state"]
        n_channels, height, width = rgb_space.shape
        self.cnn = nn.Sequential(
            nn.Conv2d(n_channels, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            x = torch.zeros(1, n_channels, height, width)
            c1 = self.cnn[1](self.cnn[0](x))
            c2 = self.cnn[3](self.cnn[2](c1))
            n_flatten = self.cnn[5](self.cnn[4](c2)).flatten(start_dim=1).shape[1]
        self.conv_shapes = {"conv1": tuple(c1.shape[1:]), "conv2": tuple(c2.shape[1:])}
        self.rgb_fc = nn.Sequential(nn.Linear(n_flatten, 256), nn.ReLU())
        # The paper projects state with a single linear layer, no activation.
        self.state_fc = nn.Linear(int(np.prod(state_space.shape)), 256)

    def conv1_features(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        """Post-ReLU conv1 activations flattened (paper's ``conv1`` tap)."""
        x = observations["rgb"].float()
        x = self.cnn[1](self.cnn[0](x))
        return x.flatten(start_dim=1)

    def conv2_features(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        """Post-ReLU conv2 activations flattened (paper's ``conv2`` tap)."""
        x = observations["rgb"].float()
        x = self.cnn[1](self.cnn[0](x))
        x = self.cnn[3](self.cnn[2](x))
        return x.flatten(start_dim=1)

    def pre_features(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        """Conv3 features before the linear projection (the paper's ``h_pre``)."""
        # self.cnn ends with Flatten; drop it and flatten the final conv map.
        return self.cnn[:-1](observations["rgb"].float()).flatten(start_dim=1)

    def conv1_to_pre(self, conv1_flat: torch.Tensor) -> torch.Tensor:
        """Downstream of the ``conv1`` tap up to ``h_pre`` (used by the Fisher probe)."""
        x = conv1_flat.view(-1, *self.conv_shapes["conv1"])
        x = self.cnn[3](self.cnn[2](x))
        x = self.cnn[5](self.cnn[4](x))
        return x.flatten(start_dim=1)

    def conv2_to_pre(self, conv2_flat: torch.Tensor) -> torch.Tensor:
        """Downstream of the ``conv2`` tap up to ``h_pre`` (used by the Fisher probe)."""
        x = conv2_flat.view(-1, *self.conv_shapes["conv2"])
        x = self.cnn[5](self.cnn[4](x))
        return x.flatten(start_dim=1)

    def rgb_features(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        """Image branch after the linear projection (the paper's ``h_fc``)."""
        return self.rgb_fc(self.cnn(observations["rgb"].float()))

    def state_features(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.state_fc(observations["state"].float())

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([self.rgb_features(observations),
                          self.state_features(observations)], dim=1)


class ReacherCNN(BaseFeaturesExtractor):
    """Feature extractor for small, low-contrast scenes.

    ``NatureCNN`` starts with an 8x8 convolution at stride 4, which keeps one cell
    per ~0.02 m of a 0.51 m viewport -- roughly the size of the whole fingertip,
    so the actor cannot resolve position to the 0.03 m success radius. This trunk
    halves the image three times instead (stride 2), keeping 4x more spatial
    detail, and keeps NatureCNN's channel widths.
    """

    def __init__(self, observation_space: spaces.Box, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        n_channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_channels, 32, kernel_size=5, stride=2), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flatten = self.cnn(torch.zeros(1, *observation_space.shape)).shape[1]
        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(observations))
