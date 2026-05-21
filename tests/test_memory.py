"""Tests for the episodic memory module."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import json
import tempfile
from marlf.memory.episodic_memory import EpisodicMemory, MemoryEntry


@pytest.fixture
def memory():
    config = {
        "capacity": 100,
        "decay_rate": 0.95,
        "confidence_threshold": 0.3,
        "pattern_merge_threshold": 0.8,
        "min_frequency": 2,
        "trend_window": 10,
    }
    return EpisodicMemory(config)


@pytest.fixture
def sample_feedback():
    return {
        "score": -0.3,
        "confidence": 0.8,
        "mistakes": [
            {"pattern": "collision", "description": "Agents collide often", "severity": 0.7},
            {"pattern": "idle", "description": "Agent 2 is idle", "severity": 0.4},
        ],
        "suggestions": [{"action": "spread out", "target_agents": ["all"], "priority": "high"}],
    }


def test_store_feedback(memory, sample_feedback):
    memory.store_feedback(sample_feedback, episode=1)
    assert len(memory.entries) == 2
    assert "collision" in memory.entries
    assert "idle" in memory.entries
    assert memory.total_feedback_stored == 2


def test_pattern_frequency_tracking(memory, sample_feedback):
    for ep in range(5):
        memory.store_feedback(sample_feedback, episode=ep)
    assert memory.entries["collision"].frequency == 5
    assert memory.entries["idle"].frequency == 5


def test_confidence_filtering(memory):
    low_conf = {
        "score": 0.1, "confidence": 0.1,
        "mistakes": [{"pattern": "fake", "description": "Low conf", "severity": 0.1}],
    }
    memory.store_feedback(low_conf, episode=1)
    assert memory.total_feedback_rejected == 1
    assert "fake" not in memory.entries


def test_pattern_merging(memory):
    fb1 = {"score": -0.2, "confidence": 0.8,
           "mistakes": [{"pattern": "collision", "description": "...", "severity": 0.5}]}
    fb2 = {"score": -0.2, "confidence": 0.8,
           "mistakes": [{"pattern": "collision", "description": "...", "severity": 0.6}]}
    memory.store_feedback(fb1, episode=1)
    memory.store_feedback(fb2, episode=2)
    assert len(memory.entries) == 1
    assert memory.entries["collision"].frequency == 2


def test_penalty_computation(memory, sample_feedback):
    for ep in range(5):
        memory.store_feedback(sample_feedback, episode=ep)
    penalty = memory.compute_penalty()
    assert penalty > 0


def test_memory_context_generation(memory, sample_feedback):
    for ep in range(5):
        memory.store_feedback(sample_feedback, episode=ep)
    context = memory.get_memory_context()
    assert "collision" in context
    assert len(context) > 50


def test_serialization(memory, sample_feedback):
    for ep in range(3):
        memory.store_feedback(sample_feedback, episode=ep)
    
    serialized = memory.serialize()
    
    new_memory = EpisodicMemory({"capacity": 100, "decay_rate": 0.95,
                                  "confidence_threshold": 0.3, "pattern_merge_threshold": 0.8,
                                  "min_frequency": 2, "trend_window": 10})
    new_memory.load(serialized)
    
    assert len(new_memory.entries) == len(memory.entries)
    assert new_memory.total_feedback_stored == memory.total_feedback_stored


def test_file_save_load(memory, sample_feedback):
    for ep in range(3):
        memory.store_feedback(sample_feedback, episode=ep)

    import os
    test_dir = Path(__file__).parent / "_test_tmp"
    test_dir.mkdir(exist_ok=True)
    path = str(test_dir / "memory_test.json")

    try:
        memory.save_to_file(path)

        new_memory = EpisodicMemory({"capacity": 100, "decay_rate": 0.95,
                                      "confidence_threshold": 0.3, "pattern_merge_threshold": 0.8,
                                      "min_frequency": 2, "trend_window": 10})
        new_memory.load_from_file(path)

        assert len(new_memory.entries) == len(memory.entries)
    finally:
        if os.path.exists(path):
            os.remove(path)
        if test_dir.exists():
            test_dir.rmdir()


def test_decay_mechanism(memory):
    fb = {"score": -0.5, "confidence": 0.9,
          "mistakes": [{"pattern": "collision", "description": "...", "severity": 0.8}]}
    memory.store_feedback(fb, episode=0)
    
    # Simulate many episodes passing
    memory.episode_count = 50
    memory._apply_decay()
    
    entry = memory.entries["collision"]
    assert entry.decay_weight < 1.0


def test_capacity_eviction(memory):
    memory.capacity = 3
    for i in range(5):
        fb = {"score": -0.1, "confidence": 0.8,
              "mistakes": [{"pattern": f"pattern_{i}", "description": "...", "severity": 0.5}]}
        memory.store_feedback(fb, episode=i)
    
    assert len(memory.entries) <= 3
