"""Pattern detection and clustering for memory module.

Detects recurring behavioral patterns from feedback history,
clusters similar mistakes, and performs trend analysis.
"""

import numpy as np
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple


class PatternDetector:
    """Detects and clusters behavioral patterns from LLM feedback history.

    Capabilities:
    - Cluster similar mistake patterns using token-based similarity
    - Identify systemic vs one-off issues
    - Track pattern co-occurrence (patterns that appear together)
    - Compute pattern severity trends over time
    """

    def __init__(self, similarity_threshold: float = 0.7):
        self.similarity_threshold = similarity_threshold
        self.pattern_clusters: Dict[str, List[str]] = {}  # cluster_name -> members
        self.co_occurrence: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    def cluster_patterns(self, patterns: List[str]) -> Dict[str, List[str]]:
        """Cluster similar pattern names together.

        Args:
            patterns: List of pattern name strings.

        Returns:
            Dict mapping cluster representative to member patterns.
        """
        if not patterns:
            return {}

        clusters: Dict[str, List[str]] = {}
        assigned = set()

        for pattern in sorted(patterns):
            if pattern in assigned:
                continue

            # Find existing cluster
            best_cluster = None
            best_sim = 0.0
            for rep in clusters:
                sim = self._token_similarity(pattern, rep)
                if sim > best_sim:
                    best_sim = sim
                    best_cluster = rep

            if best_cluster and best_sim >= self.similarity_threshold:
                clusters[best_cluster].append(pattern)
            else:
                clusters[pattern] = [pattern]
            assigned.add(pattern)

        self.pattern_clusters = clusters
        return clusters

    def detect_systemic_issues(
        self, feedback_history: List[Dict], min_occurrences: int = 3
    ) -> List[Dict[str, Any]]:
        """Identify systemic (recurring) issues vs one-off problems.

        Args:
            feedback_history: List of feedback dicts from memory.
            min_occurrences: Min occurrences to be systemic.

        Returns:
            List of systemic issue dicts with frequency and severity info.
        """
        pattern_counts = Counter()
        pattern_severities = defaultdict(list)

        for fb in feedback_history:
            for mistake in fb.get("mistakes", []):
                pattern = mistake.get("pattern", "unknown").lower()
                pattern_counts[pattern] += 1
                pattern_severities[pattern].append(
                    float(mistake.get("severity", 0.5))
                )

        systemic = []
        for pattern, count in pattern_counts.items():
            if count >= min_occurrences:
                severities = pattern_severities[pattern]
                systemic.append({
                    "pattern": pattern,
                    "occurrences": count,
                    "mean_severity": float(np.mean(severities)),
                    "max_severity": float(np.max(severities)),
                    "trend": self._severity_trend(severities),
                    "is_systemic": True,
                })

        return sorted(systemic, key=lambda x: x["occurrences"], reverse=True)

    def track_co_occurrence(self, episode_patterns: List[str]):
        """Track which patterns appear together in the same episode.

        Args:
            episode_patterns: Patterns detected in a single episode.
        """
        for i, p1 in enumerate(episode_patterns):
            for p2 in episode_patterns[i + 1:]:
                self.co_occurrence[p1][p2] += 1
                self.co_occurrence[p2][p1] += 1

    def get_correlated_patterns(self, pattern: str, min_count: int = 2) -> List[Tuple[str, int]]:
        """Get patterns that frequently co-occur with the given pattern.

        Returns:
            List of (pattern_name, co_occurrence_count) tuples.
        """
        if pattern not in self.co_occurrence:
            return []
        correlated = [
            (p, c) for p, c in self.co_occurrence[pattern].items() if c >= min_count
        ]
        return sorted(correlated, key=lambda x: x[1], reverse=True)

    def compute_pattern_embedding(self, pattern: str) -> np.ndarray:
        """Compute a simple bag-of-words embedding for a pattern name.

        Uses character n-grams for robustness to typos and variations.
        """
        # Character trigram embedding
        trigrams = set()
        padded = f"__{pattern.lower()}__"
        for i in range(len(padded) - 2):
            trigrams.add(padded[i:i+3])

        # Hash to fixed-size vector
        vec = np.zeros(64, dtype=np.float32)
        for tri in trigrams:
            idx = hash(tri) % 64
            vec[idx] += 1.0

        # Normalize
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def _token_similarity(self, a: str, b: str) -> float:
        """Token-based Jaccard similarity."""
        tokens_a = set(a.lower().replace("_", " ").replace("-", " ").split())
        tokens_b = set(b.lower().replace("_", " ").replace("-", " ").split())
        if not tokens_a or not tokens_b:
            return 1.0 if a.lower() == b.lower() else 0.0
        intersection = tokens_a & tokens_b
        union = tokens_a | tokens_b
        return len(intersection) / len(union)

    def _severity_trend(self, severities: List[float]) -> str:
        """Compute trend from severity history."""
        if len(severities) < 2:
            return "insufficient_data"
        mid = len(severities) // 2
        first = np.mean(severities[:mid])
        second = np.mean(severities[mid:])
        diff = second - first
        if diff > 0.1:
            return "worsening"
        elif diff < -0.1:
            return "improving"
        return "stable"
