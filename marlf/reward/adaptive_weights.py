"""Adaptive weight computation for dynamic reward shaping.

Computes α (LLM score weight) and β (memory penalty weight) dynamically
based on training phase, memory confidence, and LLM feedback consistency.

This is a NOVEL contribution — most papers use fixed reward shaping weights.
"""

import numpy as np
from collections import deque
from typing import Any, Dict, Optional, Tuple


class AdaptiveWeightComputer:
    """Computes dynamic α/β weights for the reward evolution engine.

    Weight evolution strategy:
    - Early training: High α (rely on LLM guidance), Low β (not enough memory)
    - Mid training: Moderate α, Growing β (memory patterns established)
    - Late training: Low α (policy learned), High β (enforce learned constraints)
    - Convergence: Both decay toward zero (let pure RL take over)

    Additional signals:
    - Memory confidence: Higher confidence → stronger β
    - LLM consistency: Inconsistent LLM → lower α
    - Reward improvement rate: Stagnation → boost both weights
    """

    def __init__(self, config: Dict[str, Any]):
        self.alpha_init = config.get("alpha_init", 0.3)
        self.beta_init = config.get("beta_init", 0.2)
        self.alpha_min = config.get("alpha_min", 0.05)
        self.alpha_max = config.get("alpha_max", 0.5)
        self.beta_min = config.get("beta_min", 0.05)
        self.beta_max = config.get("beta_max", 0.3)  # FIX: was 1.0, death spiral

        self.alpha = self.alpha_init
        self.beta = self.beta_init

        # Tracking for adaptive computation
        self.llm_score_history = deque(maxlen=50)
        self.reward_history = deque(maxlen=100)
        self.memory_confidence_history = deque(maxlen=50)

        # Phase detection
        self.phase = "warmup"  # warmup, early, mid, late, converged
        self.phase_thresholds = {
            "early": 0.1,   # 10% of total training
            "mid": 0.3,     # 30%
            "late": 0.6,    # 60%
            "converged": 0.85,  # 85%
        }

        # Beta cooldown: prevent runaway growth
        self._beta_growth_streak = 0
        self._beta_cooldown = 0
        self._beta_cooldown_threshold = 10  # Freeze after 10 consecutive growths
        self._beta_cooldown_duration = 5   # Freeze for 5 updates

    def detect_phase(self, progress: float) -> str:
        """Detect current training phase based on progress (0-1).

        Args:
            progress: Training progress as fraction (current_step / total_steps).

        Returns:
            Phase name string.
        """
        if progress < self.phase_thresholds["early"]:
            self.phase = "early"
        elif progress < self.phase_thresholds["mid"]:
            self.phase = "mid"
        elif progress < self.phase_thresholds["late"]:
            self.phase = "late"
        else:
            self.phase = "converged"
        return self.phase

    def compute_weights(
        self,
        progress: float,
        llm_score: float,
        memory_confidence: float,
        memory_penalty: float,
        recent_reward: float,
    ) -> Tuple[float, float]:
        """Compute adaptive α and β weights.

        Args:
            progress: Training progress (0 to 1).
            llm_score: Latest LLM feedback score.
            memory_confidence: Overall memory confidence (0 to 1).
            memory_penalty: Current memory penalty value.
            recent_reward: Recent average reward.

        Returns:
            Tuple of (alpha, beta).
        """
        phase = self.detect_phase(progress)

        # Record history
        self.llm_score_history.append(llm_score)
        self.reward_history.append(recent_reward)
        self.memory_confidence_history.append(memory_confidence)

        # === Phase-based base weights ===
        # FIX: Reduced early-phase alpha from 0.8 to 0.4 — don't trust
        # LLM heavily early when we have no baseline to validate against
        phase_weights = {
            "early":     (0.4 * self.alpha_init, 0.2 * self.beta_init),
            "mid":       (0.5 * self.alpha_init, 0.6 * self.beta_init),
            "late":      (0.3 * self.alpha_init, 1.0 * self.beta_init),
            "converged": (0.1 * self.alpha_init, 0.3 * self.beta_init),
        }
        base_alpha, base_beta = phase_weights.get(phase, (self.alpha_init, self.beta_init))

        # === LLM consistency factor ===
        # If LLM scores are consistent, trust them more
        if len(self.llm_score_history) >= 5:
            llm_std = np.std(list(self.llm_score_history))
            # Low std = consistent = higher alpha multiplier
            consistency_factor = max(0.5, 1.0 - llm_std)
        else:
            consistency_factor = 0.7

        # === Memory confidence factor ===
        if len(self.memory_confidence_history) >= 3:
            avg_confidence = np.mean(list(self.memory_confidence_history))
            # High confidence = stronger memory influence
            confidence_factor = 0.5 + avg_confidence
        else:
            confidence_factor = 0.7

        # === FIX #5: Remove stagnation boost ===
        # The old code boosted BOTH alpha and beta by 1.5x on stagnation.
        # With negative LLM scores, this amplified the damage.
        # Now: stagnation detection only triggers a small exploration nudge
        # via beta (memory diversity), NOT alpha (LLM damage).
        stagnation_beta_boost = 1.0
        if len(self.reward_history) >= 20:
            recent = list(self.reward_history)
            recent_std = np.std(recent[-20:])
            recent_change = abs(np.mean(recent[-10:]) - np.mean(recent[-20:-10]))
            if recent_std < 0.1 and recent_change < 0.05:
                # Stagnation: only mildly boost beta to encourage diversity
                stagnation_beta_boost = 1.15

        # === Compute final weights ===
        self.alpha = base_alpha * consistency_factor  # No stagnation boost on alpha!

        # Beta with cooldown protection
        new_beta = base_beta * confidence_factor * stagnation_beta_boost
        if new_beta > self.beta:
            self._beta_growth_streak += 1
            if self._beta_growth_streak >= self._beta_cooldown_threshold:
                self._beta_cooldown = self._beta_cooldown_duration
                self._beta_growth_streak = 0
        else:
            self._beta_growth_streak = 0

        if self._beta_cooldown > 0:
            self._beta_cooldown -= 1
            # During cooldown, don't let beta grow
            self.beta = min(self.beta, new_beta)
        else:
            self.beta = new_beta

        # Clamp to valid ranges
        self.alpha = max(self.alpha_min, min(self.alpha_max, self.alpha))
        self.beta = max(self.beta_min, min(self.beta_max, self.beta))

        return self.alpha, self.beta

    def get_state(self) -> Dict[str, Any]:
        """Get current state for logging."""
        return {
            "alpha": self.alpha,
            "beta": self.beta,
            "phase": self.phase,
            "llm_consistency": float(np.std(list(self.llm_score_history))) if self.llm_score_history else 0,
            "avg_memory_confidence": float(np.mean(list(self.memory_confidence_history))) if self.memory_confidence_history else 0,
        }
