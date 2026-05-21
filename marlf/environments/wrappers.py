"""Custom environment wrappers for reward shaping and trajectory recording."""

import numpy as np
from typing import Any, Dict, Optional


class ObservationNormWrapper:
    """Running observation normalization using Welford's online algorithm.

    Normalizes observations to approximately N(0,1) using a running
    mean/variance estimate.  This is the single most impactful RL
    improvement — it stabilizes gradients across all network layers.
    """

    def __init__(self, env, clip: float = 10.0, epsilon: float = 1e-8):
        self.env = env
        self.clip = clip
        self.epsilon = epsilon
        self._stats: Dict[str, dict] = {}  # per-agent running stats

    @property
    def agents(self):
        return self.env.agents

    def observation_space(self, agent):
        return self.env.observation_space(agent)

    def action_space(self, agent):
        return self.env.action_space(agent)

    def _init_stats(self, agent_id: str, obs: np.ndarray):
        obs = np.asarray(obs, dtype=np.float64)
        self._stats[agent_id] = {
            "mean": np.zeros_like(obs, dtype=np.float64),
            "var": np.ones_like(obs, dtype=np.float64),
            "count": 1e-4,
        }

    def _update_stats(self, agent_id: str, obs: np.ndarray):
        obs = np.asarray(obs, dtype=np.float64)
        s = self._stats[agent_id]
        s["count"] += 1
        delta = obs - s["mean"]
        s["mean"] += delta / s["count"]
        delta2 = obs - s["mean"]
        s["var"] += (delta * delta2 - s["var"]) / s["count"]

    def _normalize(self, agent_id: str, obs: np.ndarray) -> np.ndarray:
        s = self._stats[agent_id]
        std = np.sqrt(np.maximum(s["var"], self.epsilon))
        normed = (np.asarray(obs, dtype=np.float64) - s["mean"]) / std
        return np.clip(normed, -self.clip, self.clip).astype(np.float32)

    def reset(self, **kwargs):
        obs, infos = self.env.reset(**kwargs)
        for aid, o in obs.items():
            if aid not in self._stats:
                self._init_stats(aid, o)
            self._update_stats(aid, o)
            obs[aid] = self._normalize(aid, o)
        return obs, infos

    def step(self, actions):
        obs, rewards, terminations, truncations, infos = self.env.step(actions)
        for aid, o in obs.items():
            self._update_stats(aid, o)
            obs[aid] = self._normalize(aid, o)
        return obs, rewards, terminations, truncations, infos

    def get_stats(self) -> Dict:
        """Return stats for checkpointing."""
        return {aid: {k: v.tolist() if isinstance(v, np.ndarray) else v
                      for k, v in s.items()} for aid, s in self._stats.items()}


class RewardShapingWrapper:
    """Wraps a PettingZoo parallel env to apply dynamic reward shaping.
    
    Applies: shaped_reward = env_reward + alpha * llm_score + beta * memory_penalty
    
    The wrapper receives reward modifications from the reward evolution engine
    and applies them transparently to the environment's rewards.
    """

    def __init__(self, env):
        self.env = env
        self.reward_modifiers: Dict[str, float] = {}  # agent_id -> modifier
        self._agents = None
    
    @property
    def agents(self):
        return self.env.agents
    
    def observation_space(self, agent):
        return self.env.observation_space(agent)
    
    def action_space(self, agent):
        return self.env.action_space(agent)
    
    def reset(self, **kwargs):
        obs, infos = self.env.reset(**kwargs)
        self._agents = self.env.agents[:]
        self.reward_modifiers = {}
        return obs, infos
    
    def step(self, actions):
        obs, rewards, terminations, truncations, infos = self.env.step(actions)
        
        # Apply reward modifications
        shaped_rewards = {}
        for agent_id, reward in rewards.items():
            modifier = self.reward_modifiers.get(agent_id, 0.0)
            shaped_rewards[agent_id] = reward + modifier
            # Store original reward in info for logging
            if agent_id not in infos:
                infos[agent_id] = {}
            infos[agent_id]["original_reward"] = reward
            infos[agent_id]["reward_modifier"] = modifier
        
        return obs, shaped_rewards, terminations, truncations, infos
    
    def set_reward_modifier(self, agent_id: str, modifier: float):
        """Set reward modifier for an agent (from reward evolution engine)."""
        self.reward_modifiers[agent_id] = modifier
    
    def set_all_modifiers(self, modifiers: Dict[str, float]):
        """Set reward modifiers for all agents."""
        self.reward_modifiers = modifiers.copy()


class TrajectoryRecordingWrapper:
    """Records full episode trajectories for LLM analysis.
    
    Stores states, actions, rewards, and computed statistics
    for each episode to feed into the LLM feedback engine.
    """

    def __init__(self, env):
        self.env = env
        self.current_episode = []
        self.episode_stats = {}
        self._step_count = 0
    
    @property
    def agents(self):
        return self.env.agents
    
    def observation_space(self, agent):
        return self.env.observation_space(agent)
    
    def action_space(self, agent):
        return self.env.action_space(agent)
    
    def reset(self, **kwargs):
        obs, infos = self.env.reset(**kwargs)
        self.current_episode = []
        self._step_count = 0
        self.episode_stats = {aid: {"total_reward": 0.0, "steps": 0} for aid in self.env.agents}
        return obs, infos
    
    def step(self, actions):
        obs, rewards, terminations, truncations, infos = self.env.step(actions)
        
        # Record transition
        self.current_episode.append({
            "step": self._step_count,
            "actions": {k: int(v) if hasattr(v, 'item') else v for k, v in actions.items()},
            "rewards": dict(rewards),
            "terminations": dict(terminations),
        })
        
        for aid in rewards:
            if aid in self.episode_stats:
                self.episode_stats[aid]["total_reward"] += rewards[aid]
                self.episode_stats[aid]["steps"] += 1
        
        self._step_count += 1
        return obs, rewards, terminations, truncations, infos
    
    def get_episode_trajectory(self):
        """Get the recorded trajectory for the current episode."""
        return {
            "transitions": self.current_episode,
            "stats": self.episode_stats,
            "length": self._step_count,
        }

    def compute_episode_metrics(self, observations_history=None):
        """Compute detailed episode metrics for LLM analysis."""
        metrics = {
            "episode_length": self._step_count,
            "agent_rewards": {},
            "total_team_reward": 0.0,
        }
        
        for aid, stats in self.episode_stats.items():
            metrics["agent_rewards"][aid] = stats["total_reward"]
            metrics["total_team_reward"] += stats["total_reward"]
        
        return metrics


def wrap_env(env, enable_reward_shaping=True, enable_recording=True,
             enable_obs_norm=True):
    """Apply all wrappers to an environment.
    
    Args:
        env: Base PettingZoo parallel environment.
        enable_reward_shaping: Whether to add reward shaping wrapper.
        enable_recording: Whether to add trajectory recording wrapper.
        enable_obs_norm: Whether to add observation normalization.
    
    Returns:
        Wrapped environment.
    """
    if enable_obs_norm:
        env = ObservationNormWrapper(env)
    if enable_recording:
        env = TrajectoryRecordingWrapper(env)
    if enable_reward_shaping:
        env = RewardShapingWrapper(env)
    return env

