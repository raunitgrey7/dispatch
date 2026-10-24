"""Gymnasium environment around the world.

An episode step is one order arrival: the agent picks the vehicle, the world
inserts the order at the cheapest position and simulates until the next
arrival. The reward is the negative cost realised in between (kilometres
driven plus late minutes of deliveries completed), scaled by the area size so
that returns are of order one. The final step also carries the cost of
finishing all remaining deliveries, so the undiscounted return of an episode
equals minus its total cost.

``reset`` without a seed uses an internal counter rather than wall-clock
entropy, which keeps training runs reproducible.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from dispatch.config import ScenarioConfig
from dispatch.sim.features import action_mask, observation, observation_size
from dispatch.sim.world import Assign, DispatchWorld


class DispatchEnv(gym.Env[np.ndarray, np.integer]):
    """Discrete action per order arrival: the index of the vehicle that takes it."""

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(self, cfg: ScenarioConfig, reward_scale: float | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.world = DispatchWorld(cfg)
        self.reward_scale = reward_scale if reward_scale is not None else cfg.area_km
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(observation_size(cfg.n_vehicles),), dtype=np.float32
        )
        self.action_space = gym.spaces.Discrete(cfg.n_vehicles)
        self._next_seed = 0
        self._cost_seen = 0.0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start an episode; returns the observation of the first order."""
        super().reset(seed=seed)
        if seed is None:
            seed = self._next_seed
            self._next_seed += 1
        order = self.world.reset(seed)
        self._cost_seen = 0.0
        if order is None:
            return np.zeros(self.observation_space.shape, dtype=np.float32), self._info(done=True)
        return observation(self.world, order, self.world.options(order)), self._info(done=False)

    def step(self, action: np.integer | int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Assign the pending order to vehicle ``action`` and simulate to the next arrival."""
        order = self.world.act(Assign(int(action)))
        cost = self.world.realised_cost
        reward = -(cost - self._cost_seen) / self.reward_scale
        self._cost_seen = cost
        if order is None:
            return (
                np.zeros(self.observation_space.shape, dtype=np.float32),
                reward,
                True,
                False,
                self._info(done=True),
            )
        return observation(self.world, order, self.world.options(order)), reward, False, False, self._info(done=False)

    def _info(self, *, done: bool) -> dict[str, Any]:
        info: dict[str, Any] = {"time": self.world.now, "seed": self.world.seed}
        if done:
            info["metrics"] = self.world.metrics().as_dict()
            info["action_mask"] = np.zeros(self.cfg.n_vehicles, dtype=np.int8)
        else:
            assert self.world.pending is not None
            info["order_id"] = self.world.pending.id
            info["action_mask"] = action_mask(self.world.options(self.world.pending))
        return info
