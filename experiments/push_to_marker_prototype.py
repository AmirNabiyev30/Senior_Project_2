"""Small, transparent PushToMarker-style *kinematic* environment.

This is NOT Barth et al.'s MuJoCo 7-DOF arm nor a replication. A 2-D pusher
moves a square puck by contact toward a marker. Visual observations allow a
Stable-Baselines3 NatureCNN experiment; vector observations allow an MLP baseline.
"""
from __future__ import annotations
import numpy as np
import gymnasium as gym
from gymnasium import spaces

PROXY = np.array([0.70, 0.70], dtype=np.float32)
OPPOSITE = np.array([-0.70, -0.70], dtype=np.float32)


class PushToMarkerPrototype(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, target_mode="narrow", p_random=0.0, observation_mode="state", max_steps=100):
        super().__init__()
        if target_mode not in {"narrow", "random", "opposite", "mixed"}:
            raise ValueError("Unknown target_mode")
        if observation_mode not in {"state", "image"}:
            raise ValueError("Unknown observation_mode")
        self.target_mode, self.p_random = target_mode, float(p_random)
        self.observation_mode, self.max_steps = observation_mode, int(max_steps)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = (spaces.Box(0, 255, shape=(3, 84, 84), dtype=np.uint8)
                                  if observation_mode == "image" else
                                  spaces.Box(-2.0, 2.0, shape=(8,), dtype=np.float32))
        self.pusher = np.zeros(2, dtype=np.float32)
        self.puck = np.zeros(2, dtype=np.float32)
        self.marker = PROXY.copy()
        self.steps = 0

    def _random_target(self):
        return self.np_random.uniform(-0.75, 0.75, size=2).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.puck = self.np_random.uniform(-0.16, 0.16, size=2).astype(np.float32)
        self.pusher = (self.puck + np.array([-0.30, 0], dtype=np.float32)).clip(-0.9, 0.9)
        mode = self.target_mode
        if mode == "mixed":
            mode = "random" if self.np_random.random() < self.p_random else "narrow"
        if mode == "narrow":
            self.marker = (PROXY + self.np_random.uniform(-0.04, 0.04, 2)).clip(-.8, .8).astype(np.float32)
        elif mode == "opposite":
            self.marker = (OPPOSITE + self.np_random.uniform(-0.04, 0.04, 2)).clip(-.8, .8).astype(np.float32)
        else:
            self.marker = self._random_target()
        return self._observation(), self._info()

    def _info(self):
        d = float(np.linalg.norm(self.puck - self.marker))
        return {"success": d < 0.10, "target_distance": d,
                "proxy_distance": float(np.linalg.norm(self.puck - PROXY)),
                "puck_x": float(self.puck[0]), "puck_y": float(self.puck[1]),
                "marker_x": float(self.marker[0]), "marker_y": float(self.marker[1])}

    def step(self, action):
        motion = np.clip(np.asarray(action, dtype=np.float32), -1, 1) * 0.065
        next_pusher = np.clip(self.pusher + motion, -.90, .90)
        # Puck responds to pusher displacement only when the pusher touches it.
        if np.linalg.norm(next_pusher - self.puck) < 0.19:
            self.puck = np.clip(self.puck + motion * 0.75, -.9, .9)
        self.pusher = next_pusher
        self.steps += 1
        info = self._info()
        reward = (-info["target_distance"]
                  - 0.15 * float(np.linalg.norm(self.pusher - self.puck))
                  - 0.01 * float(np.sum(np.square(action))))
        if info["success"]:
            reward += 5.0
        return self._observation(), reward, bool(info["success"]), self.steps >= self.max_steps, info

    def _observation(self):
        if self.observation_mode == "state":
            return np.concatenate([self.pusher, self.puck, self.marker,
                                   self.puck - self.marker]).astype(np.float32)
        return self._frame().transpose(2, 0, 1).copy()

    def _frame(self):
        image = np.full((84, 84, 3), 245, dtype=np.uint8)
        yy, xx = np.mgrid[:84, :84]
        def dot(pos, radius, color):
            px, py = ((pos + 1) * 41.5).astype(np.float32)
            mask = (xx - px) ** 2 + (yy - (83 - py)) ** 2 <= radius ** 2
            image[mask] = color
        dot(self.marker, 6, (35, 175, 80))  # green = goal marker
        dot(self.puck, 5, (230, 140, 30))  # orange = object to push
        dot(self.pusher, 5, (35, 100, 210))  # blue = pusher
        return image

    def render(self):
        return self._frame()
