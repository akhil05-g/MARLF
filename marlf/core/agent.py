"""PPO Agent for multi-agent reinforcement learning."""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Optional, Tuple
from marlf.core.networks import ActorCriticNetwork


class PPOAgent:
    """Proximal Policy Optimization agent.
    
    Implements clipped PPO with GAE, entropy bonus, and value function clipping.
    """

    def __init__(self, network: ActorCriticNetwork, config: Dict, device: str = "cpu"):
        self.network = network
        self.device = device
        self.clip_range = config.get("clip_range", 0.2)
        self.ent_coef = config.get("ent_coef", 0.01)
        self.vf_coef = config.get("vf_coef", 0.5)
        self.max_grad_norm = config.get("max_grad_norm", 0.5)
        self.target_kl = config.get("target_kl", 0.02)

    @torch.no_grad()
    def get_action(self, obs: np.ndarray, action_bias: Optional[np.ndarray] = None):
        """Select action given observation.
        
        Returns: (action, log_prob, value) as numpy scalars.
        """
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        bias_t = None
        if action_bias is not None:
            bias_t = torch.tensor(action_bias, dtype=torch.float32, device=self.device).unsqueeze(0)
        
        action, log_prob, entropy, value = self.network.get_action_and_value(obs_t, action_bias=bias_t)
        return action.item(), log_prob.item(), value.item()

    def compute_loss(self, batch: Dict[str, torch.Tensor]):
        """Compute PPO loss components.
        
        Returns: (total_loss, policy_loss, value_loss, entropy_loss, approx_kl, clip_fraction)
        """
        _, new_log_probs, entropy, new_values = self.network.get_action_and_value(
            batch["obs"], action=batch["actions"]
        )

        # Policy loss (clipped surrogate)
        log_ratio = new_log_probs - batch["old_log_probs"]
        ratio = torch.exp(log_ratio)
        
        advantages = batch["advantages"]
        pg_loss1 = -advantages * ratio
        pg_loss2 = -advantages * torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range)
        policy_loss = torch.max(pg_loss1, pg_loss2).mean()

        # Value loss (clipped)
        values_clipped = batch["old_values"] + torch.clamp(
            new_values - batch["old_values"], -self.clip_range, self.clip_range
        )
        vf_loss1 = (new_values - batch["returns"]) ** 2
        vf_loss2 = (values_clipped - batch["returns"]) ** 2
        value_loss = 0.5 * torch.max(vf_loss1, vf_loss2).mean()

        # Entropy loss
        entropy_loss = -entropy.mean()

        # Total loss
        total_loss = policy_loss + self.vf_coef * value_loss + self.ent_coef * entropy_loss

        # Diagnostics
        with torch.no_grad():
            approx_kl = ((ratio - 1) - log_ratio).mean().item()
            clip_fraction = ((ratio - 1.0).abs() > self.clip_range).float().mean().item()

        return total_loss, policy_loss.item(), value_loss.item(), entropy_loss.item(), approx_kl, clip_fraction

    def update(self, optimizer: torch.optim.Optimizer, buffer, config: Dict):
        """Run PPO update epochs on buffer data.
        
        Returns: Dict of training metrics.
        """
        n_epochs = config.get("n_epochs", 10)
        batch_size = config.get("batch_size", 64)
        normalize_adv = config.get("normalize_advantages", True)

        metrics = {"policy_loss": [], "value_loss": [], "entropy_loss": [], "approx_kl": [], "clip_fraction": []}

        for epoch in range(n_epochs):
            for batch in buffer.get_batches(batch_size, normalize_advantages=normalize_adv):
                total_loss, pl, vl, el, kl, cf = self.compute_loss(batch)

                optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                optimizer.step()

                metrics["policy_loss"].append(pl)
                metrics["value_loss"].append(vl)
                metrics["entropy_loss"].append(el)
                metrics["approx_kl"].append(kl)
                metrics["clip_fraction"].append(cf)

            # Early stopping on KL divergence
            if np.mean(metrics["approx_kl"][-10:]) > self.target_kl:
                break

        return {k: float(np.mean(v)) for k, v in metrics.items()}
