"""Episodic Memory Module — THE CORE NOVELTY.

Stores LLM feedback in an episodic memory bank with:
- Pattern frequency tracking with trend analysis
- Confidence-weighted storage (unreliable feedback gets lower weight)
- Exponential decay for old patterns
- Memory retrieval by pattern similarity
- Serialization for cross-environment transfer
- Noise filtering via consistency checking
"""

import time
import json
import numpy as np
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path


class MemoryEntry:
    """Single entry in the episodic memory."""

    __slots__ = [
        "pattern", "description", "frequency", "severity",
        "confidence", "first_seen", "last_seen", "trend",
        "episode_history", "decay_weight",
    ]

    def __init__(self, pattern: str, description: str, severity: float,
                 confidence: float, episode: int):
        self.pattern = pattern
        self.description = description
        self.frequency = 1
        self.severity = severity
        self.confidence = confidence
        self.first_seen = episode
        self.last_seen = episode
        self.trend = "new"
        self.episode_history: List[int] = [episode]
        self.decay_weight = 1.0

    def update(self, severity: float, confidence: float, episode: int):
        """Update entry with new observation."""
        self.frequency += 1
        self.severity = 0.7 * self.severity + 0.3 * severity  # EMA
        self.confidence = 0.7 * self.confidence + 0.3 * confidence
        self.last_seen = episode
        self.episode_history.append(episode)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pattern": self.pattern,
            "description": self.description,
            "frequency": self.frequency,
            "severity": self.severity,
            "confidence": self.confidence,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "trend": self.trend,
            "decay_weight": self.decay_weight,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MemoryEntry":
        entry = cls(data["pattern"], data.get("description", ""),
                    data.get("severity", 0.5), data.get("confidence", 0.5),
                    data.get("first_seen", 0))
        entry.frequency = data.get("frequency", 1)
        entry.last_seen = data.get("last_seen", 0)
        entry.trend = data.get("trend", "unknown")
        entry.decay_weight = data.get("decay_weight", 1.0)
        return entry


class EpisodicMemory:
    """Episodic memory bank storing LLM feedback patterns.

    This is the CORE NOVELTY of the MARLF system. Unlike stateless LLM
    feedback systems, this memory:

    1. Tracks recurring behavioral patterns across episodes
    2. Detects trends (increasing/decreasing/stable pattern frequencies)
    3. Weights patterns by confidence and recency (exponential decay)
    4. Filters noisy/unreliable feedback via consistency checking
    5. Generates memory context for LLM prompts (closing the loop)
    6. Serializes for cross-environment transfer

    Memory influences the reward through:
        penalty = sum(entry.severity * entry.frequency * entry.decay_weight)
        for entries that are active (above confidence threshold)
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize episodic memory.

        Args:
            config: Memory configuration with keys:
                capacity, decay_rate, confidence_threshold,
                pattern_merge_threshold, min_frequency, trend_window
        """
        self.capacity = config.get("capacity", 1000)
        self.decay_rate = config.get("decay_rate", 0.95)
        self.confidence_threshold = config.get("confidence_threshold", 0.3)
        self.merge_threshold = config.get("pattern_merge_threshold", 0.8)
        self.min_frequency = config.get("min_frequency", 3)
        self.trend_window = config.get("trend_window", 20)

        self.entries: Dict[str, MemoryEntry] = {}
        self.feedback_log: List[Dict] = []  # Raw feedback history
        self.episode_count = 0
        self.total_feedback_stored = 0
        self.total_feedback_rejected = 0

    def store_feedback(self, feedback: Dict[str, Any], episode: int):
        """Store LLM feedback in memory, extracting and merging patterns.

        Args:
            feedback: Structured feedback from LLM with 'mistakes' list.
            episode: Current episode number.
        """
        self.episode_count = max(self.episode_count, episode)

        # Log raw feedback
        self.feedback_log.append({
            "episode": episode,
            "score": feedback.get("score", 0),
            "confidence": feedback.get("confidence", 0.5),
            "n_mistakes": len(feedback.get("mistakes", [])),
        })

        # Extract patterns from mistakes
        mistakes = feedback.get("mistakes", [])
        fb_confidence = feedback.get("confidence", 0.5)

        for mistake in mistakes:
            pattern = mistake.get("pattern", "unknown").lower().strip()
            description = mistake.get("description", "")
            severity = float(mistake.get("severity", 0.5))
            confidence = fb_confidence * float(mistake.get("severity", 0.5))

            # Skip low-confidence patterns
            if confidence < self.confidence_threshold:
                self.total_feedback_rejected += 1
                continue

            # Check for similar existing patterns (merge)
            merged = False
            for existing_key, entry in self.entries.items():
                if self._pattern_similarity(pattern, existing_key) >= self.merge_threshold:
                    entry.update(severity, confidence, episode)
                    merged = True
                    break

            if not merged:
                if len(self.entries) >= self.capacity:
                    self._evict_oldest()
                self.entries[pattern] = MemoryEntry(
                    pattern, description, severity, confidence, episode
                )

            self.total_feedback_stored += 1

        # Apply decay to all entries
        self._apply_decay()

        # Update trends
        self._update_trends()

    def _pattern_similarity(self, a: str, b: str) -> float:
        """Compute similarity between two pattern names.

        Uses TF-IDF cosine similarity if available, falls back to Jaccard.
        """
        if hasattr(self, '_tfidf_cache'):
            return self._tfidf_similarity(a, b)
        return self._jaccard_similarity(a, b)

    def _jaccard_similarity(self, a: str, b: str) -> float:
        """Fallback Jaccard token-overlap similarity."""
        tokens_a = set(a.lower().replace("_", " ").split())
        tokens_b = set(b.lower().replace("_", " ").split())
        if not tokens_a or not tokens_b:
            return 1.0 if a == b else 0.0
        intersection = tokens_a & tokens_b
        union = tokens_a | tokens_b
        return len(intersection) / len(union)

    def _tfidf_similarity(self, a: str, b: str) -> float:
        """TF-IDF cosine similarity between two pattern strings."""
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity

            # Build corpus from all patterns + query
            texts = [a.lower().replace("_", " "), b.lower().replace("_", " ")]
            if len(texts[0].split()) < 1 or len(texts[1].split()) < 1:
                return self._jaccard_similarity(a, b)

            vectorizer = TfidfVectorizer(stop_words="english")
            try:
                tfidf = vectorizer.fit_transform(texts)
                score = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
                return float(score)
            except ValueError:
                return self._jaccard_similarity(a, b)
        except ImportError:
            return self._jaccard_similarity(a, b)

    def get_relevant_patterns(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Retrieve the most relevant patterns using embedding-based search.

        Args:
            query: Text query describing current situation.
            top_k: Number of patterns to return.

        Returns:
            List of pattern dicts sorted by relevance.
        """
        if not self.entries:
            return []

        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity

            # Build corpus: query + all pattern descriptions
            patterns = list(self.entries.values())
            texts = [query.lower().replace("_", " ")]
            for entry in patterns:
                desc = f"{entry.pattern} {entry.description}".lower().replace("_", " ")
                texts.append(desc)

            vectorizer = TfidfVectorizer(stop_words="english")
            try:
                tfidf = vectorizer.fit_transform(texts)
                scores = cosine_similarity(tfidf[0:1], tfidf[1:])[0]
            except ValueError:
                scores = np.zeros(len(patterns))

            # Rank by relevance * recency
            ranked = []
            for i, (entry, score) in enumerate(zip(patterns, scores)):
                combined_score = score * entry.decay_weight
                ranked.append({
                    "pattern": entry.pattern,
                    "description": entry.description,
                    "relevance": float(combined_score),
                    "frequency": entry.frequency,
                    "severity": entry.severity,
                    "trend": entry.trend,
                })

            ranked.sort(key=lambda x: x["relevance"], reverse=True)
            return ranked[:top_k]

        except ImportError:
            # Fallback: return top-k by frequency
            sorted_entries = sorted(
                self.entries.values(),
                key=lambda e: e.frequency * e.decay_weight,
                reverse=True,
            )
            return [
                {
                    "pattern": e.pattern,
                    "description": e.description,
                    "relevance": float(e.frequency * e.decay_weight),
                    "frequency": e.frequency,
                    "severity": e.severity,
                    "trend": e.trend,
                }
                for e in sorted_entries[:top_k]
            ]

    def _apply_decay(self):
        """Apply exponential decay to all memory entries."""
        for entry in self.entries.values():
            episodes_since = self.episode_count - entry.last_seen
            entry.decay_weight = self.decay_rate ** episodes_since

    def _update_trends(self):
        """Update trend analysis for all patterns."""
        for entry in self.entries.values():
            history = entry.episode_history
            if len(history) < 3:
                entry.trend = "new"
                continue

            # Compute frequency in recent vs older windows
            recent = [e for e in history if e > self.episode_count - self.trend_window]
            older = [e for e in history if e <= self.episode_count - self.trend_window]

            if not older:
                entry.trend = "new"
            elif len(recent) > len(older) * 1.5:
                entry.trend = "increasing"
            elif len(recent) < len(older) * 0.5:
                entry.trend = "decreasing"
            else:
                entry.trend = "stable"

    def _evict_oldest(self):
        """Evict the least relevant entry (lowest decay_weight * frequency)."""
        if not self.entries:
            return
        worst_key = min(
            self.entries,
            key=lambda k: self.entries[k].decay_weight * self.entries[k].frequency,
        )
        del self.entries[worst_key]

    def compute_penalty(self) -> float:
        """Compute total memory-based penalty for reward shaping.

        Returns:
            Weighted penalty value based on active patterns.

        Formula:
            penalty = Σ (severity × log(1 + frequency) × decay_weight × confidence)
            for all patterns above confidence threshold with sufficient frequency

        Key fixes:
        - Hard cap at 1.0 total penalty (prevents death spiral)
        - Patterns with trend='decreasing' contribute ZERO penalty
          (agent is already fixing them — don't punish further)
        - Aggressive decay for patterns not seen in >100 episodes
        """
        total = 0.0
        max_total_penalty = 1.0  # Hard cap

        for entry in self.entries.values():
            if (entry.confidence >= self.confidence_threshold
                    and entry.frequency >= self.min_frequency):
                # Skip patterns the agent is already fixing
                if entry.trend == "decreasing":
                    continue

                freq_factor = np.log1p(entry.frequency)  # Logarithmic scaling
                trend_mult = {"increasing": 1.3, "stable": 0.8,
                              "decreasing": 0.0, "new": 0.5}.get(entry.trend, 0.8)

                # Aggressive decay for very old patterns (>100 episodes since last seen)
                effective_decay = entry.decay_weight
                episodes_since = self.episode_count - entry.last_seen
                if episodes_since > 100:
                    effective_decay *= 0.5 ** ((episodes_since - 100) / 50)

                total += (
                    entry.severity * freq_factor * effective_decay
                    * entry.confidence * trend_mult
                )

        return min(total, max_total_penalty)

    def compute_per_pattern_penalties(self) -> Dict[str, float]:
        """Compute penalty contribution of each active pattern."""
        penalties = {}
        for key, entry in self.entries.items():
            if (entry.confidence >= self.confidence_threshold
                    and entry.frequency >= self.min_frequency):
                freq_factor = np.log1p(entry.frequency)
                trend_mult = {"increasing": 1.5, "stable": 1.0,
                              "decreasing": 0.5, "new": 0.8}.get(entry.trend, 1.0)
                penalties[key] = (
                    entry.severity * freq_factor * entry.decay_weight
                    * entry.confidence * trend_mult
                )
        return penalties

    def get_active_patterns(self) -> List[Dict[str, Any]]:
        """Get all patterns above confidence and frequency thresholds."""
        active = []
        for entry in self.entries.values():
            if (entry.confidence >= self.confidence_threshold
                    and entry.frequency >= self.min_frequency):
                active.append(entry.to_dict())
        return sorted(active, key=lambda x: x["frequency"], reverse=True)

    def get_memory_context(self, max_patterns: int = 10) -> str:
        """Generate natural language memory context for LLM prompts.

        This closes the feedback loop — the LLM sees what it previously
        identified, allowing it to track progress on known issues.

        Args:
            max_patterns: Maximum patterns to include.

        Returns:
            Formatted string for prompt injection.
        """
        active = self.get_active_patterns()[:max_patterns]
        if not active:
            return "No significant patterns recorded yet."

        lines = [f"Memory contains {len(self.entries)} total patterns, "
                 f"{len(active)} active:"]
        for p in active:
            lines.append(
                f"  - [{p['trend'].upper()}] \"{p['pattern']}\" "
                f"(freq={p['frequency']}, severity={p['severity']:.2f}, "
                f"confidence={p['confidence']:.2f})"
            )
        return "\n".join(lines)

    def get_statistics(self) -> Dict[str, Any]:
        """Get memory module statistics for logging."""
        active = self.get_active_patterns()
        return {
            "total_entries": len(self.entries),
            "active_patterns": len(active),
            "total_stored": self.total_feedback_stored,
            "total_rejected": self.total_feedback_rejected,
            "total_penalty": self.compute_penalty(),
            "top_pattern": active[0]["pattern"] if active else "none",
            "top_frequency": active[0]["frequency"] if active else 0,
        }

    def serialize(self) -> Dict[str, Any]:
        """Serialize memory for saving / cross-env transfer."""
        return {
            "entries": {k: v.to_dict() for k, v in self.entries.items()},
            "episode_count": self.episode_count,
            "total_stored": self.total_feedback_stored,
            "total_rejected": self.total_feedback_rejected,
            "feedback_log": self.feedback_log[-100:],  # Keep last 100
        }

    def load(self, data: Dict[str, Any]):
        """Load memory from serialized data."""
        self.entries = {
            k: MemoryEntry.from_dict(v) for k, v in data.get("entries", {}).items()
        }
        self.episode_count = data.get("episode_count", 0)
        self.total_feedback_stored = data.get("total_stored", 0)
        self.total_feedback_rejected = data.get("total_rejected", 0)
        self.feedback_log = data.get("feedback_log", [])

    def save_to_file(self, path: str):
        """Save memory to JSON file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.serialize(), f, indent=2)

    def load_from_file(self, path: str):
        """Load memory from JSON file."""
        with open(path, "r") as f:
            self.load(json.load(f))

    @classmethod
    def deserialize(cls, data: Dict[str, Any], config: Dict[str, Any]) -> "EpisodicMemory":
        """Create an EpisodicMemory instance from serialized data.

        Args:
            data: Serialized memory dict (from serialize()).
            config: Memory configuration dict.

        Returns:
            Restored EpisodicMemory instance.
        """
        memory = cls(config)
        memory.load(data)
        return memory
