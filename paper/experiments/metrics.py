"""Experiment metrics collection and computation.

Computes all metrics needed for evaluation and paper:
- Convergence speed (rolling-window improvement threshold)
- Final reward
- Stability
- Sample efficiency (AUC)
- Generalization score
- Statistical significance tests (Welch's t-test, Mann-Whitney U)
- Per-agent metrics
"""

import numpy as np
from typing import Any, Dict, List, Optional, Tuple
from scipy import stats as scipy_stats


class MetricsComputer:
    """Computes research-grade metrics from training results."""

    @staticmethod
    def convergence_speed(
        rewards: List[float],
        window: int = 50,
        improvement_threshold: float = 0.02,
        min_episodes: int = 100,
    ) -> int:
        """Compute convergence speed using rolling-window improvement threshold.

        Instead of checking against a hard cutoff of best reward (which fails
        when rewards are negative or noisy), this checks when the improvement
        rate drops below a threshold — i.e., the curve has flattened.

        Args:
            rewards: Episode reward history.
            window: Rolling window size for computing mean.
            improvement_threshold: Min relative improvement to consider "still improving".
            min_episodes: Minimum episodes before convergence can be declared.

        Returns:
            Episode index where convergence was detected, or -1.
        """
        if not rewards or len(rewards) < min_episodes:
            return -1

        # Compute rolling means
        rolling = []
        for i in range(len(rewards)):
            start = max(0, i - window + 1)
            rolling.append(np.mean(rewards[start:i + 1]))

        # Check when improvement rate drops below threshold for sustained period
        stable_count = 0
        required_stable = window  # Must be stable for one full window
        for i in range(min_episodes, len(rolling)):
            prev_mean = rolling[max(0, i - window)]
            curr_mean = rolling[i]

            # Compute relative improvement
            denominator = max(abs(prev_mean), 1e-6)
            improvement = (curr_mean - prev_mean) / denominator

            if abs(improvement) < improvement_threshold:
                stable_count += 1
                if stable_count >= required_stable:
                    return i - required_stable  # Convergence started here
            else:
                stable_count = 0

        return -1

    @staticmethod
    def final_reward(rewards: List[float], window: int = 100) -> Dict[str, float]:
        """Compute final reward statistics."""
        if not rewards:
            return {"mean": 0, "std": 0, "min": 0, "max": 0}
        last = rewards[-window:]
        return {
            "mean": float(np.mean(last)),
            "std": float(np.std(last)),
            "min": float(np.min(last)),
            "max": float(np.max(last)),
        }

    @staticmethod
    def stability(rewards: List[float], window: int = 100) -> float:
        """Compute reward stability (lower = more stable)."""
        if not rewards or len(rewards) < window:
            return float("inf")
        last = rewards[-window:]
        mean = np.mean(last)
        std = np.std(last)
        if abs(mean) < 1e-8:
            return float(std)
        return float(std / abs(mean))

    @staticmethod
    def sample_efficiency(rewards: List[float]) -> float:
        """Compute sample efficiency as AUC of reward curve."""
        if not rewards:
            return 0.0
        _trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
        return float(_trapz(rewards) / len(rewards))

    @staticmethod
    def generalization_score(
        source_final: float, target_final: float, target_baseline: float
    ) -> float:
        """Compute generalization score for cross-env transfer."""
        if abs(target_baseline) < 1e-8:
            return float(target_final - target_baseline)
        return float((target_final - target_baseline) / abs(target_baseline))

    @staticmethod
    def per_agent_metrics(
        per_agent_rewards: Dict[str, List[float]], window: int = 100
    ) -> Dict[str, Dict[str, float]]:
        """Compute metrics for each individual agent.

        Args:
            per_agent_rewards: Dict of agent_id -> reward history.
            window: Window for final reward computation.

        Returns:
            Dict of agent_id -> {mean, std, min, max, trend}.
        """
        results = {}
        for agent_id, rewards in per_agent_rewards.items():
            if not rewards:
                results[agent_id] = {"mean": 0, "std": 0, "trend": 0}
                continue
            last = rewards[-window:]
            # Compute trend: linear regression slope over last window
            if len(last) > 10:
                x = np.arange(len(last))
                slope, _, _, _, _ = scipy_stats.linregress(x, last)
            else:
                slope = 0.0
            results[agent_id] = {
                "mean": float(np.mean(last)),
                "std": float(np.std(last)),
                "min": float(np.min(last)),
                "max": float(np.max(last)),
                "trend": float(slope),
            }
        return results

    @staticmethod
    def welch_ttest(
        samples_a: List[float], samples_b: List[float]
    ) -> Dict[str, float]:
        """Perform Welch's t-test (unequal variance t-test).

        Args:
            samples_a: Sample values from method A.
            samples_b: Sample values from method B.

        Returns:
            Dict with t_statistic, p_value, significant (at α=0.05).
        """
        if len(samples_a) < 2 or len(samples_b) < 2:
            return {"t_statistic": 0.0, "p_value": 1.0, "significant": False}

        t_stat, p_val = scipy_stats.ttest_ind(
            samples_a, samples_b, equal_var=False
        )
        return {
            "t_statistic": float(t_stat),
            "p_value": float(p_val),
            "significant": bool(p_val < 0.05),
        }

    @staticmethod
    def mann_whitney_u(
        samples_a: List[float], samples_b: List[float]
    ) -> Dict[str, float]:
        """Perform Mann-Whitney U test (non-parametric).

        Args:
            samples_a: Sample values from method A.
            samples_b: Sample values from method B.

        Returns:
            Dict with u_statistic, p_value, significant (at α=0.05).
        """
        if len(samples_a) < 2 or len(samples_b) < 2:
            return {"u_statistic": 0.0, "p_value": 1.0, "significant": False}

        try:
            u_stat, p_val = scipy_stats.mannwhitneyu(
                samples_a, samples_b, alternative='two-sided'
            )
        except ValueError:
            return {"u_statistic": 0.0, "p_value": 1.0, "significant": False}

        return {
            "u_statistic": float(u_stat),
            "p_value": float(p_val),
            "significant": bool(p_val < 0.05),
        }

    @staticmethod
    def compute_statistical_tests(
        method_results: Dict[str, List[float]],
        reference_method: str = "marlf_full",
    ) -> Dict[str, Dict[str, Any]]:
        """Compute statistical tests comparing all methods against reference.

        Args:
            method_results: Dict of method_name -> list of final rewards per seed.
            reference_method: Name of the reference method to compare against.

        Returns:
            Dict of method_name -> {welch_t: {...}, mann_whitney: {...}}.
        """
        if reference_method not in method_results:
            return {}

        ref_samples = method_results[reference_method]
        results = {}

        for method, samples in method_results.items():
            if method == reference_method:
                continue
            results[method] = {
                "welch_t": MetricsComputer.welch_ttest(ref_samples, samples),
                "mann_whitney": MetricsComputer.mann_whitney_u(ref_samples, samples),
                "ref_mean": float(np.mean(ref_samples)),
                "ref_std": float(np.std(ref_samples)),
                "method_mean": float(np.mean(samples)),
                "method_std": float(np.std(samples)),
                "improvement_pct": float(
                    (np.mean(ref_samples) - np.mean(samples))
                    / max(abs(np.mean(samples)), 1e-8) * 100
                ),
            }

        return results

    @staticmethod
    def compute_all(rewards: List[float]) -> Dict[str, Any]:
        """Compute all metrics from a reward history."""
        mc = MetricsComputer
        return {
            "convergence_speed": mc.convergence_speed(rewards),
            "final_reward": mc.final_reward(rewards),
            "stability": mc.stability(rewards),
            "sample_efficiency": mc.sample_efficiency(rewards),
            "total_episodes": len(rewards),
            "best_reward": float(max(rewards)) if rewards else 0.0,
            "worst_reward": float(min(rewards)) if rewards else 0.0,
        }
