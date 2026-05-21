"""Noise filter for LLM feedback — addresses unreliable feedback challenge.

Filters and discounts unreliable LLM feedback using:
- Consistency checking against trajectory statistics
- Historical agreement with past feedback patterns
- Confidence thresholding with outlier detection
"""

import numpy as np
from collections import deque
from typing import Any, Dict, List, Optional


class NoiseFilter:
    """Filters unreliable LLM feedback to improve reward signal quality.

    This addresses a REAL gap in the literature: most LLM-RL papers assume
    perfect feedback. In practice, LLMs hallucinate and give inconsistent
    scores. This filter detects and discounts such noise.
    """

    def __init__(self, config: Dict[str, Any]):
        self.enabled = config.get("enabled", True)
        self.consistency_window = config.get("consistency_window", 10)
        self.agreement_threshold = config.get("agreement_threshold", 0.6)
        self.outlier_z_threshold = config.get("outlier_z_threshold", 2.5)

        self.score_history = deque(maxlen=100)
        self.feedback_history = deque(maxlen=50)
        self.filtered_count = 0
        self.total_count = 0

    def filter_feedback(
        self, feedback: Dict[str, Any], trajectory_stats: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Filter and adjust LLM feedback for reliability.

        Args:
            feedback: Raw LLM feedback dict.
            trajectory_stats: Actual trajectory statistics for cross-checking.

        Returns:
            Filtered feedback with adjusted confidence.
        """
        self.total_count += 1

        if not self.enabled:
            return feedback

        score = feedback.get("score", 0.0)
        confidence = feedback.get("confidence", 0.5)
        original_confidence = confidence

        # 1. Outlier detection on score
        if len(self.score_history) >= 5:
            scores = np.array(self.score_history)
            mean_s = scores.mean()
            std_s = scores.std() + 1e-8
            z_score = abs(score - mean_s) / std_s
            if z_score > self.outlier_z_threshold:
                confidence *= 0.3  # Heavy discount for outliers

        # 2. Consistency check with trajectory stats
        consistency = self._check_consistency(feedback, trajectory_stats)
        confidence *= consistency

        # 3. Historical agreement check
        if len(self.feedback_history) >= 3:
            agreement = self._check_agreement(feedback)
            if agreement < self.agreement_threshold:
                confidence *= 0.5

        # Update history
        self.score_history.append(score)
        self.feedback_history.append(feedback)

        # Apply filtered confidence
        filtered = feedback.copy()
        filtered["confidence"] = max(0.05, min(1.0, confidence))
        filtered["original_confidence"] = original_confidence
        filtered["was_filtered"] = confidence < original_confidence

        if filtered["was_filtered"]:
            self.filtered_count += 1

        return filtered

    def _check_consistency(
        self, feedback: Dict, trajectory_stats: Dict
    ) -> float:
        """Check if feedback is consistent with actual trajectory data.

        Returns confidence multiplier (0.0 to 1.0).
        
        FIX #7: The old logic penalized negative LLM scores when reward
        was 'improving' — but in negative-reward envs (like Simple Spread),
        the reward IS improving (becoming less negative) and negative scores
        are actually correct early in training. This caused valid feedback
        to be discounted by 0.6×.
        """
        score = feedback.get("score", 0.0)
        mean_reward = trajectory_stats.get("mean_reward", 0.0)
        reward_trend = trajectory_stats.get("reward_trend", "stable")

        consistency = 1.0

        # If LLM says excellent but rewards are very negative AND stagnant
        if score > 0.5 and mean_reward < -5 and reward_trend != "improving":
            consistency *= 0.4

        # If LLM says terrible but rewards are clearly improving significantly
        if score < -0.7 and reward_trend == "improving":
            consistency *= 0.7  # Was 0.6 — less aggressive discount

        # If LLM says great but performance is stagnant (no improvement)
        if score > 0.7 and reward_trend == "stable" and mean_reward < 0:
            consistency *= 0.5

        return consistency

    def _check_agreement(self, feedback: Dict) -> float:
        """Check agreement of current feedback with recent history.

        Returns agreement score (0.0 to 1.0).
        """
        current_mistakes = set()
        for m in feedback.get("mistakes", []):
            current_mistakes.add(m.get("pattern", "").lower())

        if not current_mistakes:
            return 0.8  # No mistakes = neutral

        agreements = 0
        total = 0

        for past_fb in list(self.feedback_history)[-self.consistency_window:]:
            past_mistakes = set()
            for m in past_fb.get("mistakes", []):
                past_mistakes.add(m.get("pattern", "").lower())

            if past_mistakes:
                overlap = len(current_mistakes & past_mistakes)
                union = len(current_mistakes | past_mistakes)
                agreements += overlap / max(union, 1)
                total += 1

        return agreements / max(total, 1)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_processed": self.total_count,
            "filtered_count": self.filtered_count,
            "filter_rate": self.filtered_count / max(self.total_count, 1),
            "mean_score": float(np.mean(self.score_history)) if self.score_history else 0.0,
            "score_std": float(np.std(self.score_history)) if self.score_history else 0.0,
        }
