"""Rollout buffer for PPO with multi-agent support and GAE computation."""

import numpy as np
import torch
from typing import Dict, Generator, List, Optional


class RolloutBuffer:
    """Multi-agent rollout buffer with GAE computation."""

    def __init__(self, n_steps, n_agents, obs_dims, agent_ids, gamma=0.99, gae_lambda=0.95, device="cpu"):
        self.n_steps = n_steps
        self.n_agents = n_agents
        self.agent_ids = agent_ids
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = device
        self.pos = 0
        self.full = False

        self.observations = {}
        self.actions = {}
        self.rewards = {}
        self.dones = {}
        self.log_probs = {}
        self.values = {}
        self.advantages = {}
        self.returns = {}

        for aid in agent_ids:
            od = obs_dims[aid]
            self.observations[aid] = np.zeros((n_steps, od), dtype=np.float32)
            self.actions[aid] = np.zeros(n_steps, dtype=np.int64)
            self.rewards[aid] = np.zeros(n_steps, dtype=np.float32)
            self.dones[aid] = np.zeros(n_steps, dtype=np.float32)
            self.log_probs[aid] = np.zeros(n_steps, dtype=np.float32)
            self.values[aid] = np.zeros(n_steps, dtype=np.float32)
            self.advantages[aid] = np.zeros(n_steps, dtype=np.float32)
            self.returns[aid] = np.zeros(n_steps, dtype=np.float32)

    def add_batch(self, observations, actions, rewards, dones, log_probs, values):
        for aid in self.agent_ids:
            if aid in observations:
                self.observations[aid][self.pos] = observations[aid]
                self.actions[aid][self.pos] = actions[aid]
                self.rewards[aid][self.pos] = rewards[aid]
                self.dones[aid][self.pos] = float(dones[aid])
                self.log_probs[aid][self.pos] = log_probs[aid]
                self.values[aid][self.pos] = values[aid]
        self.pos += 1
        if self.pos >= self.n_steps:
            self.full = True

    def compute_gae(self, last_values, last_dones):
        for aid in self.agent_ids:
            last_gae = 0.0
            n = self.pos if not self.full else self.n_steps
            for t in reversed(range(n)):
                if t == n - 1:
                    next_nt = 1.0 - float(last_dones.get(aid, False))
                    next_val = last_values.get(aid, 0.0)
                else:
                    next_nt = 1.0 - self.dones[aid][t + 1]
                    next_val = self.values[aid][t + 1]
                delta = self.rewards[aid][t] + self.gamma * next_val * next_nt - self.values[aid][t]
                last_gae = delta + self.gamma * self.gae_lambda * next_nt * last_gae
                self.advantages[aid][t] = last_gae
            self.returns[aid] = self.advantages[aid] + self.values[aid]

    def get_batches(self, batch_size, normalize_advantages=True):
        n = self.pos if not self.full else self.n_steps

        # Handle heterogeneous obs dims by padding to max dim
        max_obs_dim = max(self.observations[a].shape[1] for a in self.agent_ids)
        obs_parts = []
        for a in self.agent_ids:
            data = self.observations[a][:n]
            if data.shape[1] < max_obs_dim:
                pad = np.zeros((data.shape[0], max_obs_dim - data.shape[1]), dtype=np.float32)
                data = np.concatenate([data, pad], axis=1)
            obs_parts.append(data)
        all_obs = np.concatenate(obs_parts)
        all_act = np.concatenate([self.actions[a][:n] for a in self.agent_ids])
        all_lp = np.concatenate([self.log_probs[a][:n] for a in self.agent_ids])
        all_adv = np.concatenate([self.advantages[a][:n] for a in self.agent_ids])
        all_ret = np.concatenate([self.returns[a][:n] for a in self.agent_ids])
        all_val = np.concatenate([self.values[a][:n] for a in self.agent_ids])

        if normalize_advantages:
            all_adv = (all_adv - all_adv.mean()) / (all_adv.std() + 1e-8)

        all_obs = torch.tensor(all_obs, dtype=torch.float32, device=self.device)
        all_act = torch.tensor(all_act, dtype=torch.long, device=self.device)
        all_lp = torch.tensor(all_lp, dtype=torch.float32, device=self.device)
        all_adv = torch.tensor(all_adv, dtype=torch.float32, device=self.device)
        all_ret = torch.tensor(all_ret, dtype=torch.float32, device=self.device)
        all_val = torch.tensor(all_val, dtype=torch.float32, device=self.device)

        total = len(all_obs)
        indices = np.arange(total)
        np.random.shuffle(indices)

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            idx = indices[start:end]
            yield {
                "obs": all_obs[idx], "actions": all_act[idx],
                "old_log_probs": all_lp[idx], "advantages": all_adv[idx],
                "returns": all_ret[idx], "old_values": all_val[idx],
            }

    def reset(self):
        self.pos = 0
        self.full = False

    def get_episode_data(self):
        n = self.pos if not self.full else self.n_steps
        return {aid: {"states": self.observations[aid][:n].copy(), "actions": self.actions[aid][:n].copy(),
                       "rewards": self.rewards[aid][:n].copy()} for aid in self.agent_ids}
