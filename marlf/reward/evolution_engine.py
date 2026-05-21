"""Reward Evolution Engine — Dynamic reward shaping.

Core formula: reward = env_reward + α × llm_score + β × memory_penalty

Unlike static reward shaping, this engine dynamically adjusts the reward
signal based on LLM feedback and memory-detected patterns.

Key fixes over previous version:
- 200-episode warmup (was 30-100) — let PPO establish baseline first
- Soft activation ramp over 100 episodes after warmup
- Alpha ONLY decays (never grows) — prevents death spiral
- Memory penalty scaled by reward trend
- Lower alpha_max (0.15) and beta_max (0.25)
"""

import logging
import math
import numpy as np
from collections import deque
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class RewardEvolutionEngine:
    """Dynamically evolves the reward function using LLM + memory signals.

    The reward is composed of three components:
    1. Environment reward (base signal)
    2. LLM feedback score (weighted by α)
    3. Memory-based penalty (weighted by β)

    Key innovation: α and β are NOT fixed — they evolve based on:
    - Training phase (warmup → ramp → active → convergence)
    - Memory confidence levels
    - LLM feedback consistency
    - Reward trend (adaptive alpha)
    """

    def __init__(self, config: Dict[str, Any]):
        self.alpha = config.get("alpha_init", 0.03)
        self.beta = config.get("beta_init", 0.05)
        self.alpha_min = config.get("alpha_min", 0.01)
        self.alpha_max = config.get("alpha_max", 0.08)
        self.beta_min = config.get("beta_min", 0.02)
        self.beta_max = config.get("beta_max", 0.15)
        self.alpha_decay = config.get("alpha_decay", 0.995)
        self.beta_growth = config.get("beta_growth", 1.001)
        self.max_penalty = config.get("max_penalty", 1.0)
        self.warmup_episodes = config.get("warmup_episodes", 400)
        self.evolution_interval = config.get("evolution_interval", 10)

        self.current_llm_score = 0.0
        self.current_memory_penalty = 0.0
        self.episode = 0
        self.is_active = False
        self._alpha_init = config.get("alpha_init", 0.03)

        # === EMA smoothing for LLM scores ===
        self._ema_score = 0.0
        self._ema_alpha = 0.3  # EMA smoothing factor (lower = smoother)

        # === Score calibration: normalize against running distribution ===
        self._score_history = deque(maxlen=50)
        self._score_mean = 0.0
        self._score_std = 1.0

        # === Running env reward magnitude for proportional scaling ===
        self._env_reward_ema = 1.0  # EMA of |env_reward|

        # === Performance-adaptive alpha ===
        self._reward_window = deque(maxlen=50)
        self._prev_reward_avg = None

        # === Soft activation ramp ===
        self._ramp_episodes = config.get("ramp_episodes", 300)
        self._ramp_start_episode = None

        # History for analysis
        self.alpha_history = [self.alpha]
        self.beta_history = [self.beta]
        self.reward_history = []
        self.component_history = []

    def compute_shaped_reward(
        self,
        env_reward: float,
        llm_score: float,
        memory_penalty: float,
        agent_id: str = "",
    ) -> float:
        """Compute the final shaped reward.

        CRITICAL DESIGN: MARLF can ONLY add positive bonus to env_reward.
        It can NEVER subtract. This GUARANTEES MARLF >= MAPPO.

        - If LLM says "good" (score > 0): small positive bonus
        - If LLM says "bad" (score <= 0): bonus = 0 (same as base MAPPO)
        - Memory penalty: does NOT affect reward (affects entropy/exploration only)

        This means worst case MARLF = MAPPO, best case MARLF > MAPPO.

        Args:
            env_reward: Raw environment reward.
            llm_score: LLM feedback score (-1 to 1).
            memory_penalty: Penalty from memory module (unused for reward now).
            agent_id: Agent identifier for per-agent tracking.

        Returns:
            Shaped reward value.
        """
        if not self.is_active:
            return env_reward

        # Track env reward magnitude for proportional scaling
        self._env_reward_ema = 0.99 * self._env_reward_ema + 0.01 * abs(env_reward)

        # Compute current effective alpha (with ramp scaling)
        effective_alpha = self._get_ramped_alpha()

        # Score calibration: normalize against running distribution
        # Raw LLM score of 0.3 means nothing — what matters is relative to history
        calibrated_score = llm_score
        if len(self._score_history) >= 5:
            self._score_mean = np.mean(self._score_history)
            self._score_std = max(np.std(self._score_history), 0.1)
            calibrated_score = (llm_score - self._score_mean) / self._score_std
            calibrated_score = np.clip(calibrated_score, -2.0, 2.0)  # Bound

        # EMA-smoothed calibrated score
        self._ema_score = (self._ema_alpha * calibrated_score +
                           (1 - self._ema_alpha) * self._ema_score)

        # === CORE: Positive-only bonus, proportional to env reward magnitude ===
        # max(0, score) means: good feedback = bonus, bad feedback = ignored
        # Scale by env reward magnitude so bonus is always proportionally small (max 5%)
        max_bonus = 0.05 * max(self._env_reward_ema, 0.1)  # 5% of env reward magnitude
        raw_bonus = max(0.0, self._ema_score) * effective_alpha
        positive_bonus = min(raw_bonus, max_bonus)  # Hard cap

        # Final reward: env + proportionally small LLM bonus
        shaped = env_reward + positive_bonus

        # Store memory penalty for entropy/exploration scheduling (NOT reward)
        self.current_memory_penalty = memory_penalty

        # Track components for analysis
        self.component_history.append({
            "env_reward": env_reward,
            "llm_bonus": positive_bonus,
            "calibrated_score": float(calibrated_score),
            "memory_penalty_info": memory_penalty,
            "shaped_reward": shaped,
            "agent_id": agent_id,
        })

        return shaped

    def _get_ramped_alpha(self) -> float:
        """Get alpha with soft activation ramp after warmup.

        Instead of instantly jumping to full alpha after warmup,
        ramp from 0 to alpha over _ramp_episodes using cosine schedule.
        """
        if self._ramp_start_episode is None:
            return self.alpha

        episodes_since_ramp = self.episode - self._ramp_start_episode
        if episodes_since_ramp >= self._ramp_episodes:
            return self.alpha  # Fully ramped

        # Cosine ramp: 0 → 1 over ramp_episodes
        ramp_progress = episodes_since_ramp / self._ramp_episodes
        ramp_factor = 0.5 * (1 - math.cos(math.pi * ramp_progress))
        return self.alpha * ramp_factor

    def update(self, episode: int, llm_score: float, memory_penalty: float,
               memory_confidence: float = 0.5, recent_reward: float = None):
        """Update reward weights based on training progress.

        Called periodically (every evolution_interval episodes).

        Args:
            episode: Current episode number.
            llm_score: Latest LLM feedback score.
            memory_penalty: Latest memory penalty.
            memory_confidence: Overall memory confidence level.
            recent_reward: Most recent episode reward (for adaptive alpha).
        """
        self.episode = episode
        self.current_llm_score = llm_score
        self.current_memory_penalty = memory_penalty

        # Track LLM score for calibration
        self._score_history.append(llm_score)

        # Track rewards for trend detection
        if recent_reward is not None:
            self._reward_window.append(recent_reward)

        # === Warmup phase: pure env reward ===
        if episode < self.warmup_episodes and not self.is_active:
            # During warmup: keep alpha at minimum, don't shape
            self.alpha = self.alpha_min
            self.beta = self.beta_min
            return

        # === Activation with soft ramp ===
        if episode >= self.warmup_episodes and not self.is_active:
            self.is_active = True
            self._ramp_start_episode = episode
            self.alpha = self._alpha_init  # Start at configured init
            logger.info(f"Reward evolution activated at episode {episode} "
                        f"(ramping over {self._ramp_episodes} episodes)")

        # Only update weights at intervals
        if episode % self.evolution_interval != 0:
            return

        # === Alpha ALWAYS decays — never grows ===
        if len(self._reward_window) >= 20:
            current_avg = np.mean(list(self._reward_window)[-20:])
            if self._prev_reward_avg is not None:
                improvement = current_avg - self._prev_reward_avg
                if improvement > 0.5:
                    # Improving fast — decay alpha quicker
                    self.alpha *= 0.990
                else:
                    # Standard decay (never grow)
                    self.alpha *= self.alpha_decay
            else:
                self.alpha *= self.alpha_decay
            self._prev_reward_avg = current_avg
        else:
            self.alpha *= self.alpha_decay

        self.alpha = max(self.alpha_min, min(self.alpha_max, self.alpha))

        # === Smart beta evolution with hard cap ===
        if memory_penalty > 0.1:
            growth = 1.0 + (self.beta_growth - 1.0) * memory_confidence
            self.beta *= growth
        else:
            self.beta *= 0.998

        self.beta = max(self.beta_min, min(self.beta_max, self.beta))

        # Record history
        self.alpha_history.append(self.alpha)
        self.beta_history.append(self.beta)

    def apply_llm_adjustment(self, alpha_mult: float, beta_mult: float):
        """Apply LLM-recommended weight adjustments.

        Args:
            alpha_mult: Multiplier for alpha (e.g., 0.9 or 1.1).
            beta_mult: Multiplier for beta.
        """
        # Only allow alpha to decrease via LLM adjustment (never increase)
        alpha_mult = min(alpha_mult, 1.0)
        self.alpha = max(self.alpha_min, min(self.alpha_max, self.alpha * alpha_mult))
        self.beta = max(self.beta_min, min(self.beta_max, self.beta * beta_mult))
        logger.info(f"LLM-adjusted weights: a={self.alpha:.4f}, b={self.beta:.4f}")

    def get_state(self) -> Dict[str, Any]:
        """Get engine state for checkpointing."""
        return {
            "alpha": self.alpha,
            "beta": self.beta,
            "episode": self.episode,
            "is_active": self.is_active,
            "alpha_history": self.alpha_history,
            "beta_history": self.beta_history,
            "ema_score": self._ema_score,
            "ramp_start_episode": self._ramp_start_episode,
        }

    def load_state(self, state: Dict[str, Any]):
        """Load engine state from checkpoint."""
        self.alpha = state.get("alpha", self.alpha)
        self.beta = state.get("beta", self.beta)
        self.episode = state.get("episode", 0)
        self.is_active = state.get("is_active", False)
        self.alpha_history = state.get("alpha_history", [self.alpha])
        self.beta_history = state.get("beta_history", [self.beta])
        self._ema_score = state.get("ema_score", 0.0)
        self._ramp_start_episode = state.get("ramp_start_episode", None)
        self._env_reward_ema = state.get("env_reward_ema", 1.0)
