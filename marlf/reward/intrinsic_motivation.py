"""LLM-Guided Intrinsic Motivation Module — NOVEL CONTRIBUTION.

The core problem with LLM feedback is it's SPARSE — only every N episodes.
Between feedback intervals, agents get no guidance from the LLM.

This module solves that by converting sparse LLM feedback into DENSE
per-step intrinsic reward signals:

1. LLM gives feedback: "agents should spread apart more"
2. This module extracts a behavioral directive
3. Every step, it computes a small intrinsic bonus based on whether
   agents are following the directive

This creates continuous dense reward from sparse LLM wisdom.

Innovation: No other MARL paper uses LLM feedback as an intrinsic
motivation signal. This bridges the gap between sparse high-level
guidance and dense low-level reward signals.

Reference inspired by:
- Curiosity-driven exploration (Pathak et al., 2017)
- Hindsight Experience Replay (Andrychowicz et al., 2017)
- But uniquely: LLM-generated intrinsic goals, not self-supervised
"""

import logging
import numpy as np
from collections import deque
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# Behavioral directives extracted from LLM feedback
DIRECTIVE_TEMPLATES = {
    "spread": {
        "keywords": ["spread", "apart", "cover", "distribute", "disperse", "separate"],
        "compute": "agent_dispersion",
        "description": "Reward agents for maximizing inter-agent distance",
    },
    "converge": {
        "keywords": ["converge", "gather", "group", "together", "coordinate", "meet"],
        "compute": "agent_convergence",
        "description": "Reward agents for minimizing inter-agent distance",
    },
    "pursue": {
        "keywords": ["chase", "pursue", "catch", "intercept", "surround", "encircle"],
        "compute": "pursuit_efficiency",
        "description": "Reward agents for closing distance to target",
    },
    "communicate": {
        "keywords": ["communicate", "signal", "share", "inform", "coordinate", "reference"],
        "compute": "communication_quality",
        "description": "Reward agents for communication channel usage",
    },
    "explore": {
        "keywords": ["explore", "discover", "visit", "new", "diverse", "variety"],
        "compute": "exploration_bonus",
        "description": "Reward agents for visiting novel state regions",
    },
    "efficiency": {
        "keywords": ["efficient", "optimal", "minimize", "fastest", "direct", "shortest"],
        "compute": "action_efficiency",
        "description": "Reward agents for direct, efficient actions",
    },
}


class IntrinsicMotivationModule:
    """Converts sparse LLM feedback into dense per-step intrinsic rewards.

    This is the bridge between high-level LLM wisdom and low-level
    reward signals that the policy optimizer can learn from.

    Architecture:
    ┌─────────────────┐     ┌──────────────────┐     ┌─────────────┐
    │  LLM Feedback   │────>│ Directive Parser  │────>│ Active      │
    │  (sparse, N eps)│     │ (keyword match)   │     │ Directives  │
    └─────────────────┘     └──────────────────┘     └──────┬──────┘
                                                            │
    ┌─────────────────┐     ┌──────────────────┐            │
    │ Per-step        │<────│ Intrinsic Reward  │<───────────┘
    │ Bonus Signal    │     │ Computation       │
    └─────────────────┘     └──────────────────┘
    """

    def __init__(self, config: Dict[str, Any] = None):
        config = config or {}
        self.enabled = config.get("enabled", False)  # FIX: disabled by default
        # FIX: Reduced from 0.05 to 0.01 — intrinsic bonuses must be tiny
        self.bonus_scale = config.get("bonus_scale", 0.01)
        self.decay_rate = config.get("decay_rate", 0.985)   # FIX: even faster decay
        self.max_directives = config.get("max_directives", 2)  # FIX: fewer active directives

        # Active behavioral directives
        self._active_directives: List[Dict[str, Any]] = []

        # State tracking for bonus computation
        self._prev_positions: Dict[str, np.ndarray] = {}
        self._state_visits: Dict[str, int] = {}
        self._step_count = 0

        # Stats
        self._total_bonus = 0.0
        self._total_steps = 0
        self._directive_history: List[str] = []

    def parse_llm_feedback(self, feedback: Dict[str, Any]):
        """Extract behavioral directives from LLM feedback.

        Scans feedback text for keywords that map to known behavioral
        objectives, then activates corresponding intrinsic reward signals.

        Args:
            feedback: LLM feedback dict with 'suggestions', 'analysis', etc.
        """
        if not self.enabled:
            return

        # Extract text from all feedback fields
        text_parts = []
        for key in ["suggestions", "analysis", "reasoning", "description",
                     "reward_analysis", "patterns"]:
            val = feedback.get(key, "")
            if isinstance(val, str):
                text_parts.append(val.lower())
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, str):
                        text_parts.append(item.lower())
                    elif isinstance(item, dict):
                        text_parts.append(str(item).lower())

        full_text = " ".join(text_parts)
        if not full_text.strip():
            return

        # Match directives
        matched = []
        for directive_name, template in DIRECTIVE_TEMPLATES.items():
            score = sum(1 for kw in template["keywords"] if kw in full_text)
            if score >= 2:  # Need at least 2 keyword matches
                matched.append({
                    "name": directive_name,
                    "compute_fn": template["compute"],
                    "strength": min(score / len(template["keywords"]), 1.0),
                    "description": template["description"],
                })

        if matched:
            # Sort by strength, keep top N
            matched.sort(key=lambda x: x["strength"], reverse=True)
            self._active_directives = matched[:self.max_directives]
            names = [d["name"] for d in self._active_directives]
            self._directive_history.extend(names)
            logger.info(f"Intrinsic motivation: activated directives {names}")

    def compute_bonus(
        self,
        observations: Dict[str, np.ndarray],
        actions: Dict[str, int],
        agent_ids: List[str],
    ) -> Dict[str, float]:
        """Compute per-agent intrinsic bonus for current step.

        Args:
            observations: Current observations per agent.
            actions: Actions taken per agent.
            agent_ids: List of active agent IDs.

        Returns:
            Dict of agent_id -> intrinsic bonus value.
        """
        if not self.enabled or not self._active_directives:
            return {aid: 0.0 for aid in agent_ids}

        self._step_count += 1
        bonuses = {aid: 0.0 for aid in agent_ids}

        for directive in self._active_directives:
            fn_name = directive["compute_fn"]
            strength = directive["strength"]

            # Compute directive-specific bonus
            if fn_name == "agent_dispersion":
                bonus = self._compute_dispersion_bonus(observations, agent_ids)
            elif fn_name == "agent_convergence":
                bonus = self._compute_convergence_bonus(observations, agent_ids)
            elif fn_name == "pursuit_efficiency":
                bonus = self._compute_pursuit_bonus(observations, agent_ids)
            elif fn_name == "exploration_bonus":
                bonus = self._compute_exploration_bonus(observations, agent_ids)
            elif fn_name == "action_efficiency":
                bonus = self._compute_efficiency_bonus(observations, actions, agent_ids)
            elif fn_name == "communication_quality":
                bonus = self._compute_communication_bonus(observations, agent_ids)
            else:
                bonus = {aid: 0.0 for aid in agent_ids}

            # Scale and accumulate — ONLY positive bonuses
            for aid in agent_ids:
                b = strength * self.bonus_scale * bonus.get(aid, 0.0)
                bonuses[aid] += max(0.0, b)  # FIX: NEVER negative

        # Decay directive strengths over time
        for d in self._active_directives:
            d["strength"] *= self.decay_rate

        # Remove weak directives
        self._active_directives = [d for d in self._active_directives
                                    if d["strength"] > 0.01]

        # Track stats
        total = sum(bonuses.values())
        self._total_bonus += total
        self._total_steps += 1

        # Update previous positions
        for aid in agent_ids:
            if aid in observations:
                obs = np.array(observations[aid], dtype=np.float32)
                # Extract position (first 2-4 values in most MPE envs)
                self._prev_positions[aid] = obs[:min(4, len(obs))]

        return bonuses

    def _compute_dispersion_bonus(self, obs: Dict, agents: List[str]) -> Dict[str, float]:
        """Reward agents for spreading apart."""
        positions = self._extract_positions(obs, agents)
        if len(positions) < 2:
            return {aid: 0.0 for aid in agents}

        # Average pairwise distance
        bonus = {}
        for aid in agents:
            if aid not in positions:
                bonus[aid] = 0.0
                continue
            distances = [np.linalg.norm(positions[aid] - positions[other])
                        for other in positions if other != aid]
            # Higher distance = higher bonus (normalized)
            avg_dist = np.mean(distances) if distances else 0
            bonus[aid] = np.tanh(avg_dist)  # Bounded [0, 1]

        return bonus

    def _compute_convergence_bonus(self, obs: Dict, agents: List[str]) -> Dict[str, float]:
        """Reward agents for coming together."""
        positions = self._extract_positions(obs, agents)
        if len(positions) < 2:
            return {aid: 0.0 for aid in agents}

        centroid = np.mean(list(positions.values()), axis=0)
        bonus = {}
        for aid in agents:
            if aid not in positions:
                bonus[aid] = 0.0
                continue
            dist_to_center = np.linalg.norm(positions[aid] - centroid)
            bonus[aid] = np.tanh(1.0 / (dist_to_center + 0.1))  # Closer = higher

        return bonus

    def _compute_pursuit_bonus(self, obs: Dict, agents: List[str]) -> Dict[str, float]:
        """Reward agents for closing distance to target (last agent is prey)."""
        positions = self._extract_positions(obs, agents)
        if len(positions) < 2:
            return {aid: 0.0 for aid in agents}

        # Assume last agent is the prey/target
        agent_list = list(positions.keys())
        target_pos = positions[agent_list[-1]]

        bonus = {}
        for aid in agent_list[:-1]:
            dist = np.linalg.norm(positions[aid] - target_pos)
            # Check if closing distance
            prev = self._prev_positions.get(aid)
            if prev is not None:
                prev_dist = np.linalg.norm(prev[:2] - target_pos)
                improvement = prev_dist - dist  # Positive = getting closer
                bonus[aid] = np.tanh(improvement * 5)
            else:
                bonus[aid] = 0.0

        # Prey gets negative bonus (penalized for being caught)
        bonus[agent_list[-1]] = 0.0

        return bonus

    def _compute_exploration_bonus(self, obs: Dict, agents: List[str]) -> Dict[str, float]:
        """Reward agents for visiting novel state regions."""
        bonus = {}
        for aid in agents:
            if aid not in obs:
                bonus[aid] = 0.0
                continue
            # Hash observation into a state key
            obs_arr = np.array(obs[aid], dtype=np.float32)
            state_key = f"{aid}_" + "_".join(f"{x:.1f}" for x in obs_arr[:4])
            visit_count = self._state_visits.get(state_key, 0) + 1
            self._state_visits[state_key] = visit_count
            # Novelty bonus: inversely proportional to visit count
            bonus[aid] = 1.0 / np.sqrt(visit_count)

        # Limit state visit dictionary size
        if len(self._state_visits) > 10000:
            # Keep only recent entries by removing least frequent
            sorted_keys = sorted(self._state_visits, key=self._state_visits.get)
            for k in sorted_keys[:5000]:
                del self._state_visits[k]

        return bonus

    def _compute_efficiency_bonus(self, obs: Dict, actions: Dict, agents: List[str]) -> Dict[str, float]:
        """Reward agents for taking diverse, purposeful actions."""
        bonus = {}
        for aid in agents:
            prev = self._prev_positions.get(aid)
            if prev is not None and aid in obs:
                curr = np.array(obs[aid], dtype=np.float32)[:min(4, len(obs[aid]))]
                movement = np.linalg.norm(curr - prev)
                # Reward movement (no penalty for staying still anymore)
                bonus[aid] = max(0.0, np.tanh(movement * 3))  # FIX: no negative penalty
            else:
                bonus[aid] = 0.0
        return bonus

    def _compute_communication_bonus(self, obs: Dict, agents: List[str]) -> Dict[str, float]:
        """Reward consistent action patterns (proxy for communication)."""
        # In reference env, communication is implicit in observations
        # Reward diversity in observations (indicates active channel use)
        bonus = {}
        for aid in agents:
            if aid in obs:
                obs_arr = np.array(obs[aid], dtype=np.float32)
                # Higher entropy in observations = more information flowing
                obs_var = np.var(obs_arr)
                bonus[aid] = np.tanh(obs_var)
            else:
                bonus[aid] = 0.0
        return bonus

    def _extract_positions(self, obs: Dict, agents: List[str]) -> Dict[str, np.ndarray]:
        """Extract 2D positions from observations."""
        positions = {}
        for aid in agents:
            if aid in obs:
                arr = np.array(obs[aid], dtype=np.float32)
                # MPE obs typically starts with [vel_x, vel_y, pos_x, pos_y, ...]
                # or [pos_x, pos_y, ...] depending on environment
                if len(arr) >= 4:
                    positions[aid] = arr[2:4]  # Usually positions at index 2,3
                elif len(arr) >= 2:
                    positions[aid] = arr[:2]
        return positions

    def get_stats(self) -> Dict[str, Any]:
        """Get module statistics."""
        return {
            "enabled": self.enabled,
            "active_directives": len(self._active_directives),
            "directive_names": [d["name"] for d in self._active_directives],
            "avg_bonus": self._total_bonus / max(self._total_steps, 1),
            "total_steps": self._total_steps,
            "unique_states_visited": len(self._state_visits),
            "directive_history": self._directive_history[-20:],
        }

    def get_state(self) -> Dict[str, Any]:
        """Get state for checkpointing."""
        return {
            "active_directives": self._active_directives,
            "step_count": self._step_count,
            "total_bonus": self._total_bonus,
            "total_steps": self._total_steps,
        }

    def load_state(self, state: Dict[str, Any]):
        """Load state from checkpoint."""
        self._active_directives = state.get("active_directives", [])
        self._step_count = state.get("step_count", 0)
        self._total_bonus = state.get("total_bonus", 0.0)
        self._total_steps = state.get("total_steps", 0)
