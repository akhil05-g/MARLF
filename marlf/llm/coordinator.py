"""LLM-based multi-agent coordination module.

Uses Gemini to generate role assignments and action biases
that softly guide agent policies toward better coordination.

Robustness layers:
1. Response validation — verifies JSON structure before accepting
2. Last-good caching — stores last successful coordination for reuse
3. Intelligent fallback — generates heuristic biases if LLM fails
4. Type-safe parsing — handles all edge cases in response format
"""

import logging
import numpy as np
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class LLMCoordinator:
    """Coordinates multi-agent behavior using LLM-generated role assignments.

    The coordinator periodically queries the LLM for strategic role assignments
    and converts them into action biases that softly guide agent policies
    without overriding the learned behavior.
    """

    def __init__(self, feedback_engine, config: Dict[str, Any]):
        """Initialize coordinator.

        Args:
            feedback_engine: LLMFeedbackEngine instance.
            config: Configuration dict with coordination_interval, etc.
        """
        self.engine = feedback_engine
        self.coordination_interval = config.get("coordination_interval", 100)
        self.current_assignments: Dict[str, Dict] = {}
        self.action_biases: Dict[str, np.ndarray] = {}
        self.last_coordination_episode = -self.coordination_interval  # Force first call
        self.coordination_history: List[Dict] = []
        self.bias_decay = config.get("bias_decay", 0.90)  # FIX: faster decay (was 0.95)
        self._training_progress = 0.0

        # === Robustness layers ===
        self._last_good_result: Optional[Dict] = None  # Cache last successful coordination
        self._consecutive_failures = 0
        self._total_successes = 0

    def should_coordinate(self, episode: int) -> bool:
        """Check if coordination update is due."""
        return (episode - self.last_coordination_episode) >= self.coordination_interval

    def _validate_response(self, result: Dict, agent_ids: List[str], action_space_size: int) -> bool:
        """Validate that the LLM response has usable coordination data.
        
        Returns True if the response contains at least one valid agent assignment
        with either priority_actions or action_bias.
        """
        if not isinstance(result, dict):
            return False

        assignments = result.get("role_assignments", {})
        if not isinstance(assignments, dict) or not assignments:
            return False

        # Check at least one agent has valid data
        for key, assignment in assignments.items():
            if not isinstance(assignment, dict):
                continue
            # Valid if has priority_actions (new format) or action_bias (old format)
            priority_actions = assignment.get("priority_actions", [])
            action_bias = assignment.get("action_bias", [])
            if (isinstance(priority_actions, list) and len(priority_actions) > 0):
                return True
            if (isinstance(action_bias, list) and len(action_bias) == action_space_size):
                return True

        return False

    def _extract_biases(self, assignments: Dict, agent_ids: List[str], action_space_size: int) -> Dict[str, np.ndarray]:
        """Extract action biases from validated assignments.
        
        Handles both new format (priority_actions + bias_strength) and
        old format (action_bias array).
        """
        biases = {}
        for agent_id in agent_ids:
            bias = None

            # Try to find agent in assignments (handle various naming)
            for key, assignment in assignments.items():
                if not isinstance(assignment, dict):
                    continue
                if agent_id in key or key in agent_id:
                    # New format: priority_actions + bias_strength
                    priority_actions = assignment.get("priority_actions", [])
                    bias_strength = assignment.get("bias_strength", 0.15)

                    # Type-safe: ensure numeric
                    try:
                        bias_strength = float(bias_strength)
                    except (TypeError, ValueError):
                        bias_strength = 0.05
                    # FIX: Cap bias_strength at 0.05 (was 0.15) — tiny nudges only
                    bias_strength = max(0.01, min(0.05, bias_strength))
                    # FIX: Only activate after 40% training progress (was min(0.5, progress))
                    # Below 40%, biases are zero — let policy learn freely first
                    progress_gate = max(0.0, (self._training_progress - 0.4) / 0.6)
                    bias_strength *= progress_gate

                    if isinstance(priority_actions, list) and priority_actions:
                        # FIX: ONLY positive boosts, NO negative penalties
                        # Old code: bias[non_priority] = -bias_strength/n_actions (HURTS)
                        # New code: bias[non_priority] = 0 (NEUTRAL)
                        bias = np.zeros(action_space_size, dtype=np.float32)
                        for idx in priority_actions:
                            try:
                                idx = int(idx)
                                if 0 <= idx < action_space_size:
                                    bias[idx] = bias_strength  # Positive only
                            except (TypeError, ValueError):
                                continue
                    else:
                        # Fallback: old action_bias format — clamp to positive only
                        raw_bias = assignment.get("action_bias", [])
                        if isinstance(raw_bias, list) and len(raw_bias) == action_space_size:
                            try:
                                bias = np.array(raw_bias, dtype=np.float32)
                                bias = np.clip(bias, 0.0, 0.3)  # FIX: positive only
                            except (ValueError, TypeError):
                                bias = None
                    break

            if bias is None:
                bias = np.zeros(action_space_size, dtype=np.float32)

            biases[agent_id] = bias
        return biases

    def _generate_heuristic_biases(self, agent_ids: List[str], action_space_size: int, env_type: str) -> Dict[str, np.ndarray]:
        """Generate intelligent heuristic biases when LLM fails.
        
        FIX: These are now VERY small positive-only nudges.
        Old code had negative components that hurt the policy.
        """
        biases = {}
        n_agents = len(agent_ids)

        for i, agent_id in enumerate(agent_ids):
            bias = np.zeros(action_space_size, dtype=np.float32)

            # Very small positive nudge for diversified exploration
            # FIX: Reduced from 0.05 to 0.01 and gated by progress
            progress_gate = max(0.0, (self._training_progress - 0.4) / 0.6)
            strength = 0.01 * progress_gate
            # Each agent gets a slight preference for different actions
            preferred_action = (i + 1) % action_space_size  # Skip no-op (0)
            bias[preferred_action] = strength

            biases[agent_id] = bias

        logger.info(f"Generated heuristic coordination biases for {n_agents} agents")
        return biases

    def set_training_progress(self, progress: float):
        """Set training progress for bias scaling.

        Args:
            progress: Training progress from 0.0 to 1.0.
        """
        self._training_progress = max(0.0, min(1.0, progress))

    def update_coordination(
        self,
        trajectory_summary: str,
        agent_ids: List[str],
        env_type: str,
        action_space_size: int,
        episode: int,
    ) -> Dict[str, np.ndarray]:
        """Query LLM for new coordination strategy and update action biases.

        Robustness pipeline:
        1. Call LLM → validate response → extract biases → SUCCESS
        2. If LLM fails → use last-good cached result → extract biases
        3. If no cache → generate heuristic biases (never zero)

        Returns:
            Dict of agent_id -> action bias array.
        """
        try:
            result = self.engine.get_coordination(
                trajectory_summary=trajectory_summary,
                n_agents=len(agent_ids),
                env_type=env_type,
                action_space_size=action_space_size,
            )

            # Layer 1: Validate the response structure
            if self._validate_response(result, agent_ids, action_space_size):
                # SUCCESS — extract biases and cache
                self.current_assignments = result.get("role_assignments", {})
                self.action_biases = self._extract_biases(
                    self.current_assignments, agent_ids, action_space_size
                )
                self._last_good_result = result  # Cache for future fallback
                self._consecutive_failures = 0
                self._total_successes += 1
                self.last_coordination_episode = episode

                # Record history
                self.coordination_history.append({
                    "episode": episode,
                    "source": "llm",
                    "strategy": result.get("strategy", ""),
                    "rules": result.get("coordination_rules", []),
                    "assignments": {
                        k: v.get("role", "unknown") if isinstance(v, dict) else "unknown"
                        for k, v in self.current_assignments.items()
                    },
                })

                logger.info(
                    f"Coordination updated at episode {episode}: "
                    f"strategy='{result.get('strategy', 'N/A')[:80]}'"
                )
            else:
                # Response was malformed — try cached result
                logger.warning(f"Coordination response invalid at episode {episode}. Trying cached result.")
                self._use_fallback(agent_ids, action_space_size, env_type, episode)

        except Exception as e:
            logger.warning(f"Coordination LLM call failed: {e}")
            self._use_fallback(agent_ids, action_space_size, env_type, episode)

        return self.action_biases

    def _use_fallback(self, agent_ids: List[str], action_space_size: int, env_type: str, episode: int):
        """Fallback pipeline: cached result → heuristic biases."""
        self._consecutive_failures += 1
        self.last_coordination_episode = episode

        # Layer 2: Use last-good cached coordination
        if self._last_good_result and self._validate_response(self._last_good_result, agent_ids, action_space_size):
            self.current_assignments = self._last_good_result.get("role_assignments", {})
            self.action_biases = self._extract_biases(
                self.current_assignments, agent_ids, action_space_size
            )
            logger.info(f"Using cached coordination (from {self._total_successes} previous successes)")
            return

        # Layer 3: Generate heuristic biases (NEVER return zero biases)
        self.action_biases = self._generate_heuristic_biases(agent_ids, action_space_size, env_type)

    def get_action_bias(self, agent_id: str) -> Optional[np.ndarray]:
        """Get current action bias for an agent.

        Args:
            agent_id: Agent identifier.

        Returns:
            Action bias array or None if no coordination active.
        """
        bias = self.action_biases.get(agent_id)
        if bias is not None and np.any(bias != 0):
            return bias
        return None

    def decay_biases(self):
        """Apply decay to action biases over time.

        This ensures that LLM coordination influence naturally fades,
        allowing the learned policy to take over gradually.
        """
        for agent_id in self.action_biases:
            self.action_biases[agent_id] *= self.bias_decay

    def get_role(self, agent_id: str) -> str:
        """Get the current role assigned to an agent."""
        for key, assignment in self.current_assignments.items():
            if agent_id in key or key in agent_id:
                if isinstance(assignment, dict):
                    return assignment.get("role", "unassigned")
        return "unassigned"

    def get_state(self) -> Dict[str, Any]:
        """Get coordinator state for logging/saving."""
        return {
            "current_assignments": self.current_assignments,
            "action_biases": {k: v.tolist() for k, v in self.action_biases.items()},
            "last_episode": self.last_coordination_episode,
            "history_length": len(self.coordination_history),
            "total_successes": self._total_successes,
            "consecutive_failures": self._consecutive_failures,
            "has_cached_result": self._last_good_result is not None,
        }
