"""Trajectory collector and summarizer for LLM consumption.

Collects per-episode trajectory data and generates natural language
summaries that the LLM feedback engine can analyze.
"""

import numpy as np
from collections import deque
from typing import Any, Dict, List, Optional


class TrajectoryCollector:
    """Collects and summarizes episode trajectories for LLM analysis.
    
    Maintains a buffer of recent episodes and generates structured
    summaries suitable for LLM prompts.
    """

    def __init__(self, buffer_size: int = 100):
        self.buffer_size = buffer_size
        self.episode_buffer = deque(maxlen=buffer_size)
        self.total_episodes = 0

    def record_episode(self, trajectory_data: Dict[str, Any], episode_metrics: Dict[str, Any]):
        """Record a completed episode.
        
        Args:
            trajectory_data: Raw trajectory from TrajectoryRecordingWrapper.
            episode_metrics: Computed metrics for the episode.
        """
        entry = {
            "episode_id": self.total_episodes,
            "trajectory": trajectory_data,
            "metrics": episode_metrics,
        }
        self.episode_buffer.append(entry)
        self.total_episodes += 1

    def get_recent_episodes(self, n: int = 5) -> List[Dict]:
        """Get the n most recent episodes."""
        return list(self.episode_buffer)[-n:]

    def generate_summary(self, n_episodes: int = 5, env_type: str = "cooperative") -> str:
        """Generate a natural language summary of recent episodes for LLM.
        
        Args:
            n_episodes: Number of recent episodes to summarize.
            env_type: Type of environment for context.
        
        Returns:
            Natural language summary string.
        """
        recent = self.get_recent_episodes(n_episodes)
        if not recent:
            return "No episodes recorded yet."

        lines = [f"=== Summary of Last {len(recent)} Episodes ==="]
        lines.append(f"Environment type: {env_type}")
        lines.append(f"Total episodes completed: {self.total_episodes}")
        lines.append("")

        # Aggregate statistics
        all_rewards = {}
        all_lengths = []

        for ep in recent:
            metrics = ep["metrics"]
            all_lengths.append(metrics.get("episode_length", 0))
            
            agent_rewards = metrics.get("agent_rewards", {})
            for aid, rew in agent_rewards.items():
                if aid not in all_rewards:
                    all_rewards[aid] = []
                all_rewards[aid].append(rew)

        # Overall stats
        lines.append(f"Average episode length: {np.mean(all_lengths):.1f}")
        total_team = sum(np.mean(v) for v in all_rewards.values())
        lines.append(f"Average team reward: {total_team:.3f}")
        lines.append("")

        # Per-agent stats
        lines.append("Per-agent performance:")
        for aid, rewards in sorted(all_rewards.items()):
            mean_r = np.mean(rewards)
            std_r = np.std(rewards)
            trend = self._compute_trend(rewards)
            lines.append(f"  {aid}: mean={mean_r:.3f}, std={std_r:.3f}, trend={trend}")

        lines.append("")

        # Behavioral patterns from trajectories
        patterns = self._detect_patterns(recent, env_type)
        if patterns:
            lines.append("Detected behavioral patterns:")
            for p in patterns:
                lines.append(f"  - {p}")

        # Last episode details
        last = recent[-1]
        lines.append("")
        lines.append("Most recent episode detail:")
        traj = last["trajectory"]
        if "transitions" in traj and traj["transitions"]:
            lines.append(f"  Steps: {traj['length']}")
            # Summarize action distributions
            action_counts = {}
            for t in traj["transitions"]:
                for aid, act in t.get("actions", {}).items():
                    if aid not in action_counts:
                        action_counts[aid] = {}
                    action_counts[aid][act] = action_counts[aid].get(act, 0) + 1
            
            for aid, counts in sorted(action_counts.items()):
                total = sum(counts.values())
                dist = {k: f"{v/total:.0%}" for k, v in sorted(counts.items())}
                lines.append(f"  {aid} action distribution: {dist}")

        return "\n".join(lines)

    def _compute_trend(self, values: List[float]) -> str:
        """Compute trend direction from a list of values."""
        if len(values) < 2:
            return "insufficient_data"
        
        mid = len(values) // 2
        first_half = np.mean(values[:mid]) if mid > 0 else values[0]
        second_half = np.mean(values[mid:])
        
        diff = second_half - first_half
        threshold = abs(first_half) * 0.1 + 0.01  # 10% or minimum 0.01
        
        if diff > threshold:
            return "improving"
        elif diff < -threshold:
            return "declining"
        return "stable"

    def _detect_patterns(self, episodes: List[Dict], env_type: str) -> List[str]:
        """Detect behavioral patterns from episode data."""
        patterns = []
        
        if not episodes:
            return patterns

        # Check for reward stagnation
        rewards = []
        for ep in episodes:
            total = sum(ep["metrics"].get("agent_rewards", {}).values())
            rewards.append(total)
        
        if len(rewards) >= 3:
            std = np.std(rewards)
            if std < 0.05:
                patterns.append(f"Reward stagnation detected (std={std:.4f})")
        
        # Check for very short/long episodes
        lengths = [ep["metrics"].get("episode_length", 0) for ep in episodes]
        avg_len = np.mean(lengths)
        if avg_len < 5:
            patterns.append("Episodes ending very quickly - agents may be failing immediately")
        
        # Check for uneven agent performance
        agent_totals = {}
        for ep in episodes:
            for aid, rew in ep["metrics"].get("agent_rewards", {}).items():
                if aid not in agent_totals:
                    agent_totals[aid] = []
                agent_totals[aid].append(rew)
        
        if len(agent_totals) >= 2:
            means = [np.mean(v) for v in agent_totals.values()]
            if max(means) - min(means) > 0.5:
                patterns.append("Significant performance gap between agents")
        
        # Check for action diversity
        for ep in episodes[-1:]:
            traj = ep["trajectory"]
            if "transitions" in traj:
                for t in traj["transitions"]:
                    for aid, act in t.get("actions", {}).items():
                        pass  # Already covered by action distribution in summary
        
        if not patterns:
            patterns.append("No obvious negative patterns detected")
        
        return patterns

    def get_statistics(self) -> Dict[str, Any]:
        """Get aggregate statistics across all recorded episodes."""
        if not self.episode_buffer:
            return {"total_episodes": 0}
        
        all_rewards = []
        all_lengths = []
        for ep in self.episode_buffer:
            total = sum(ep["metrics"].get("agent_rewards", {}).values())
            all_rewards.append(total)
            all_lengths.append(ep["metrics"].get("episode_length", 0))
        
        return {
            "total_episodes": self.total_episodes,
            "buffer_size": len(self.episode_buffer),
            "mean_reward": float(np.mean(all_rewards)),
            "std_reward": float(np.std(all_rewards)),
            "mean_length": float(np.mean(all_lengths)),
            "reward_trend": self._compute_trend(all_rewards[-20:]) if len(all_rewards) >= 2 else "N/A",
        }
