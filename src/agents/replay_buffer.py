from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Batch:
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_obs: np.ndarray
    dones: np.ndarray
    discounts: np.ndarray
    next_masks: np.ndarray


class ReplayBuffer:
    def __init__(self, obs_dim: int, n_actions: int, capacity: int, seed: int = 0):
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.capacity = int(capacity)

        self.rng = np.random.default_rng(seed)

        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity,), dtype=np.int64)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)
        self.discounts = np.zeros((self.capacity,), dtype=np.float32)
        self.next_masks = np.zeros((self.capacity, n_actions), dtype=np.float32)

        self.idx = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        discount: float,
        next_mask: np.ndarray,
    ) -> None:
        i = self.idx
        self.obs[i] = obs
        self.actions[i] = int(action)
        self.rewards[i] = float(reward)
        self.next_obs[i] = next_obs
        self.dones[i] = 1.0 if done else 0.0
        self.discounts[i] = float(discount)
        self.next_masks[i] = next_mask.astype(np.float32)

        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def sample(self, batch_size: int) -> Batch:
        assert self.size > 0
        b = min(int(batch_size), self.size)
        idxs = self.rng.integers(0, self.size, size=b, endpoint=False)

        return Batch(
            obs=self.obs[idxs],
            actions=self.actions[idxs],
            rewards=self.rewards[idxs],
            next_obs=self.next_obs[idxs],
            dones=self.dones[idxs],
            discounts=self.discounts[idxs],
            next_masks=self.next_masks[idxs],
        )
