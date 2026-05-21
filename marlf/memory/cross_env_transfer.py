"""Cross-environment memory transfer — KEY DIFFERENTIATOR.

Transfers learned behavioral patterns from one environment to another,
enabling generalization of knowledge across different tasks.
"""

import json
import logging
import numpy as np
from typing import Any, Dict, List, Optional, Tuple

from marlf.memory.episodic_memory import EpisodicMemory, MemoryEntry
from marlf.memory.pattern_detector import PatternDetector

logger = logging.getLogger(__name__)

# Abstract pattern mapping across environments
# Maps environment-specific patterns to abstract behavioral categories
ABSTRACT_PATTERN_MAP = {
    # Spatial patterns
    "collision": "spatial_conflict",
    "overlap": "spatial_conflict",
    "crowding": "spatial_conflict",
    "clustering": "spatial_conflict",
    "capture_vulnerability": "spatial_conflict",
    # Coordination patterns
    "uncoordinated": "coordination_failure",
    "uneven_contribution": "coordination_failure",
    "role_confusion": "coordination_failure",
    "poor_performance": "coordination_failure",
    # Strategy patterns
    "stagnation": "learning_stall",
    "idle": "learning_stall",
    "suboptimal_strategy": "strategy_issue",
    "exploration_failure": "strategy_issue",
    # Communication patterns
    "miscommunication": "communication_failure",
    "signal_ignored": "communication_failure",
}


class CrossEnvTransfer:
    """Transfers memory patterns across different environments.

    This is a KEY contribution: most RL+LLM papers test on single environments.
    This module enables knowledge transfer by:

    1. Abstracting environment-specific patterns into general categories
    2. Computing transfer confidence based on pattern generality
    3. Initializing memory for new environments with transferred knowledge
    4. Tracking transfer effectiveness over time
    """

    def __init__(self, config: Dict[str, Any]):
        self.transfer_confidence_min = config.get("transfer_confidence_min", 0.5)
        self.pattern_detector = PatternDetector()
        self.transfer_history: List[Dict] = []
        self.transfer_effectiveness: Dict[str, float] = {}

    def abstract_pattern(self, pattern: str) -> str:
        """Map a specific pattern to an abstract category.

        Args:
            pattern: Environment-specific pattern name.

        Returns:
            Abstract pattern category.
        """
        pattern_lower = pattern.lower().strip()

        # Direct mapping
        if pattern_lower in ABSTRACT_PATTERN_MAP:
            return ABSTRACT_PATTERN_MAP[pattern_lower]

        # Fuzzy matching via token overlap
        best_match = None
        best_sim = 0.0
        for specific, abstract in ABSTRACT_PATTERN_MAP.items():
            sim = self.pattern_detector._token_similarity(pattern_lower, specific)
            if sim > best_sim:
                best_sim = sim
                best_match = abstract

        if best_match and best_sim >= 0.5:
            return best_match

        return "general_issue"

    def compute_transfer_confidence(self, entry: MemoryEntry) -> float:
        """Compute how transferable a memory entry is to a new environment.

        High-confidence transfers:
        - High frequency patterns (they're general, not one-off)
        - Patterns with abstract mappings (they generalize)
        - High confidence entries (the LLM was sure about them)
        - Patterns with decreasing trends (lessons learned)

        Low-confidence transfers:
        - Low frequency (might be env-specific)
        - Very recent patterns (not enough evidence)
        - Low confidence entries
        """
        score = 0.0

        # Frequency factor (log-scaled)
        freq_factor = min(np.log1p(entry.frequency) / 3.0, 1.0)
        score += 0.3 * freq_factor

        # Abstraction factor (is it mappable?)
        abstract = self.abstract_pattern(entry.pattern)
        if abstract != "general_issue":
            score += 0.25
        else:
            score += 0.05

        # Confidence factor
        score += 0.25 * entry.confidence

        # Trend factor (resolved issues are more transferable as lessons)
        trend_scores = {
            "decreasing": 0.8,  # Lesson learned
            "stable": 0.6,
            "increasing": 0.4,  # Still unresolved
            "new": 0.3,
        }
        score += 0.2 * trend_scores.get(entry.trend, 0.5)

        return min(score, 1.0)

    def extract_transferable(self, source_memory: EpisodicMemory) -> List[Dict[str, Any]]:
        """Extract transferable patterns from source environment memory.

        Args:
            source_memory: Memory from the source environment.

        Returns:
            List of transferable pattern dicts with confidence scores.
        """
        transferable = []
        for key, entry in source_memory.entries.items():
            confidence = self.compute_transfer_confidence(entry)
            if confidence >= self.transfer_confidence_min:
                transferable.append({
                    "original_pattern": key,
                    "abstract_pattern": self.abstract_pattern(key),
                    "transfer_confidence": confidence,
                    "severity": entry.severity,
                    "frequency": entry.frequency,
                    "trend": entry.trend,
                    "description": entry.description,
                })

        return sorted(transferable, key=lambda x: x["transfer_confidence"], reverse=True)

    def transfer(
        self,
        source_memory: EpisodicMemory,
        target_memory: EpisodicMemory,
        source_env: str,
        target_env: str,
    ) -> Dict[str, Any]:
        """Transfer knowledge from source to target environment memory.

        Args:
            source_memory: Memory from completed environment.
            target_memory: Memory for new environment (may be empty).
            source_env: Source environment name.
            target_env: Target environment name.

        Returns:
            Transfer report with statistics.
        """
        transferable = self.extract_transferable(source_memory)

        transferred = 0
        skipped = 0

        for item in transferable:
            pattern = item["abstract_pattern"]

            # Check if pattern already exists in target
            if pattern in target_memory.entries:
                # Boost existing pattern confidence
                existing = target_memory.entries[pattern]
                existing.confidence = min(
                    1.0,
                    existing.confidence + item["transfer_confidence"] * 0.2,
                )
                transferred += 1
                continue

            # Create new entry in target memory
            severity = item["severity"] * item["transfer_confidence"]
            entry = MemoryEntry(
                pattern=pattern,
                description=f"[Transferred from {source_env}] {item['description']}",
                severity=severity,
                confidence=item["transfer_confidence"] * 0.8,  # Discount
                episode=0,
            )
            entry.frequency = max(1, item["frequency"] // 2)  # Halve frequency
            entry.trend = "transferred"

            target_memory.entries[pattern] = entry
            transferred += 1

        report = {
            "source_env": source_env,
            "target_env": target_env,
            "total_patterns_source": len(source_memory.entries),
            "transferable_found": len(transferable),
            "transferred": transferred,
            "skipped": skipped,
            "patterns": [t["abstract_pattern"] for t in transferable[:10]],
        }

        self.transfer_history.append(report)
        logger.info(
            f"Memory transfer {source_env} → {target_env}: "
            f"{transferred}/{len(transferable)} patterns transferred"
        )

        return report

    def evaluate_transfer_effectiveness(
        self,
        pre_transfer_performance: float,
        post_transfer_performance: float,
        env_name: str,
    ) -> float:
        """Evaluate how much transfer improved performance.

        Args:
            pre_transfer_performance: Avg reward before transfer.
            post_transfer_performance: Avg reward after transfer.
            env_name: Environment name.

        Returns:
            Effectiveness score (positive = helpful).
        """
        effectiveness = post_transfer_performance - pre_transfer_performance
        self.transfer_effectiveness[env_name] = effectiveness
        return effectiveness
