from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .networks import MLPQNetwork
from .replay_buffer import ReplayBuffer, Batch


@dataclass
class DQNHyperParams:
    lr: float = 1e-3
    gamma: float = 0.98
    grad_clip: float = 5.0
    target_update_every: int = 200
    hidden_sizes: Tuple[int, int] = (256, 256)


class SharedDQNAgent:
    """
    参数共享 DQN：一套 Q 网络供所有团队(agent)共用。
    动作可用 mask：invalid 的 Q 置为 -inf。
    """

    def __init__(self, obs_dim: int, n_actions: int, hp: DQNHyperParams, device: str = "cpu"):
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.hp = hp
        self.device = torch.device(device)

        self.q = MLPQNetwork(obs_dim, n_actions, hidden_sizes=hp.hidden_sizes).to(self.device)
        self.q_tgt = MLPQNetwork(obs_dim, n_actions, hidden_sizes=hp.hidden_sizes).to(self.device)
        self.q_tgt.load_state_dict(self.q.state_dict())

        self.opt = torch.optim.Adam(self.q.parameters(), lr=hp.lr)

        self.train_steps = 0


def q_values(self, obs_batch: np.ndarray) -> np.ndarray:
    """Return Q-values for a batch of observations. Shape: [B, n_actions]."""
    with torch.no_grad():
        x = torch.from_numpy(obs_batch).float().to(self.device)
        q = self.q(x).cpu().numpy()
    return q
    def act(self, obs: np.ndarray, eps: float, action_mask: Optional[np.ndarray] = None) -> int:
        if action_mask is None:
            action_mask = np.ones(self.n_actions, dtype=bool)

        valid_idx = np.where(action_mask)[0]
        if len(valid_idx) == 0:
            return int(self.n_actions - 1)

        if np.random.rand() < eps:
            return int(np.random.choice(valid_idx))

        q = self.q_values(obs[None, :]).squeeze(0)

        q[~action_mask.astype(bool)] = -1e9
        return int(np.argmax(q))

    def update(self, rb: ReplayBuffer, batch_size: int) -> float:
        batch = rb.sample(batch_size)

        obs = torch.from_numpy(batch.obs).float().to(self.device)
        actions = torch.from_numpy(batch.actions).long().to(self.device)
        rewards = torch.from_numpy(batch.rewards).float().to(self.device)
        next_obs = torch.from_numpy(batch.next_obs).float().to(self.device)
        dones = torch.from_numpy(batch.dones).float().to(self.device)
        discounts = torch.from_numpy(batch.discounts).float().to(self.device)
        next_masks = torch.from_numpy(batch.next_masks).float().to(self.device)

        q_all = self.q(obs)
        q_a = q_all.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # Double DQN: online 选动作，target 评估
            q_next_online = self.q(next_obs)
            q_next_online = q_next_online + (next_masks - 1.0) * 1e9  # invalid -> -inf

            a_star = torch.argmax(q_next_online, dim=1, keepdim=True)

            q_next_tgt = self.q_tgt(next_obs)
            q_next_tgt = q_next_tgt.gather(1, a_star).squeeze(1)

            target = rewards + (1.0 - dones) * discounts * q_next_tgt

        loss = F.smooth_l1_loss(q_a, target)

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), self.hp.grad_clip)
        self.opt.step()

        self.train_steps += 1
        if self.train_steps % self.hp.target_update_every == 0:
            self.q_tgt.load_state_dict(self.q.state_dict())

        return float(loss.item())

    def save(self, path: str) -> None:
        torch.save({"state_dict": self.q.state_dict(), "obs_dim": self.obs_dim, "n_actions": self.n_actions}, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.q.load_state_dict(ckpt["state_dict"])
        self.q_tgt.load_state_dict(ckpt["state_dict"])
