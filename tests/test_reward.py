"""Tests for reward evolution engine and noise filter."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from marlf.reward.evolution_engine import RewardEvolutionEngine
from marlf.reward.noise_filter import NoiseFilter


@pytest.fixture
def reward_engine():
    config = {
        "alpha_init": 0.3, "beta_init": 0.2,
        "alpha_min": 0.05, "alpha_max": 0.5,
        "beta_min": 0.05, "beta_max": 1.0,
        "alpha_decay": 0.99, "beta_growth": 1.01,
        "max_penalty": 2.0, "warmup_episodes": 10,
        "evolution_interval": 5,
    }
    return RewardEvolutionEngine(config)


@pytest.fixture
def noise_filter():
    config = {
        "enabled": True,
        "consistency_window": 5,
        "agreement_threshold": 0.6,
        "outlier_z_threshold": 2.0,
    }
    return NoiseFilter(config)


def test_shaped_reward_before_warmup(reward_engine):
    """Before warmup, shaped reward = env reward."""
    reward = reward_engine.compute_shaped_reward(1.0, 0.5, 0.3)
    assert reward == 1.0  # Not active yet


def test_shaped_reward_after_warmup(reward_engine):
    """After warmup, reward includes LLM and memory components."""
    reward_engine.update(15, 0.5, 0.3)  # Activate
    reward = reward_engine.compute_shaped_reward(1.0, 0.5, 0.3)
    assert reward != 1.0
    assert reward > 0.5  # env + positive llm - small penalty


def test_alpha_decay(reward_engine):
    """Alpha should decay over time."""
    initial_alpha = reward_engine.alpha
    reward_engine.update(15, 0.0, 0.0)
    for i in range(20, 200, 5):
        reward_engine.update(i, 0.0, 0.1)
    assert reward_engine.alpha < initial_alpha


def test_beta_growth(reward_engine):
    """Beta should grow when problems persist."""
    reward_engine.update(15, 0.0, 0.0)
    initial_beta = reward_engine.beta
    for i in range(20, 200, 5):
        reward_engine.update(i, -0.5, 0.5)
    assert reward_engine.beta > initial_beta


def test_max_penalty_clamping(reward_engine):
    """Memory penalty should be clamped to max_penalty."""
    reward_engine.update(15, 0.0, 0.0)
    reward = reward_engine.compute_shaped_reward(0.0, 0.0, 100.0)
    # Should use max_penalty (2.0), not 100.0
    assert reward >= -reward_engine.beta * 2.0 - 0.01


def test_state_save_load(reward_engine):
    reward_engine.update(20, 0.5, 0.3)
    state = reward_engine.get_state()
    
    new_engine = RewardEvolutionEngine({"alpha_init": 0.1, "beta_init": 0.1,
                                         "alpha_min": 0.05, "alpha_max": 0.5,
                                         "beta_min": 0.05, "beta_max": 1.0,
                                         "alpha_decay": 0.99, "beta_growth": 1.01,
                                         "max_penalty": 2.0, "warmup_episodes": 10,
                                         "evolution_interval": 5})
    new_engine.load_state(state)
    assert new_engine.alpha == reward_engine.alpha
    assert new_engine.is_active == reward_engine.is_active


# Noise filter tests

def test_noise_filter_outlier_detection(noise_filter):
    """Outlier scores should get reduced confidence."""
    # Build history
    for _ in range(10):
        noise_filter.filter_feedback(
            {"score": 0.0, "confidence": 0.8, "mistakes": []},
            {"mean_reward": -2.0, "reward_trend": "stable"},
        )
    
    # Submit outlier
    result = noise_filter.filter_feedback(
        {"score": 0.95, "confidence": 0.8, "mistakes": []},
        {"mean_reward": -2.0, "reward_trend": "stable"},
    )
    assert result["confidence"] < 0.8
    assert result["was_filtered"] is True


def test_noise_filter_consistency_check(noise_filter):
    """Feedback contradicting trajectory stats should be discounted."""
    result = noise_filter.filter_feedback(
        {"score": 0.9, "confidence": 0.9, "mistakes": []},
        {"mean_reward": -10.0, "reward_trend": "declining"},
    )
    assert result["confidence"] < 0.9


def test_noise_filter_stats(noise_filter):
    for _ in range(5):
        noise_filter.filter_feedback(
            {"score": 0.0, "confidence": 0.5, "mistakes": []},
            {"mean_reward": 0, "reward_trend": "stable"},
        )
    stats = noise_filter.get_stats()
    assert stats["total_processed"] == 5
