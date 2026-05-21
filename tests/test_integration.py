"""Integration tests for the main MARLF pipeline."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import numpy as np
from marlf.core.networks import ActorCriticNetwork, MultiAgentNetworkManager
from marlf.core.buffer import RolloutBuffer
from marlf.core.agent import PPOAgent
from marlf.trajectory.collector import TrajectoryCollector
from marlf.memory.episodic_memory import EpisodicMemory
from marlf.memory.cross_env_transfer import CrossEnvTransfer
from marlf.reward.evolution_engine import RewardEvolutionEngine


def test_network_forward():
    net = ActorCriticNetwork(obs_dim=18, action_dim=5, hidden_sizes=[64, 64])
    import torch
    obs = torch.randn(4, 18)
    action, log_prob, entropy, value = net.get_action_and_value(obs)
    assert action.shape == (4,)
    assert log_prob.shape == (4,)
    assert value.shape == (4,)


def test_buffer_gae():
    agent_ids = ["agent_0", "agent_1"]
    obs_dims = {"agent_0": 18, "agent_1": 18}
    buffer = RolloutBuffer(n_steps=10, n_agents=2, obs_dims=obs_dims,
                           agent_ids=agent_ids, gamma=0.99, gae_lambda=0.95)

    for step in range(10):
        buffer.add_batch(
            observations={a: np.random.randn(18).astype(np.float32) for a in agent_ids},
            actions={a: np.random.randint(0, 5) for a in agent_ids},
            rewards={a: np.random.randn() for a in agent_ids},
            dones={a: step == 9 for a in agent_ids},
            log_probs={a: np.random.randn() for a in agent_ids},
            values={a: np.random.randn() for a in agent_ids},
        )

    buffer.compute_gae({"agent_0": 0.0, "agent_1": 0.0},
                       {"agent_0": True, "agent_1": True})

    # Check that advantages are computed
    assert not np.all(buffer.advantages["agent_0"] == 0)

    # Check batches
    batch_count = 0
    for batch in buffer.get_batches(batch_size=8):
        batch_count += 1
        assert "obs" in batch
        assert "advantages" in batch
    assert batch_count > 0


def test_ppo_update():
    import torch
    net = ActorCriticNetwork(obs_dim=18, action_dim=5, hidden_sizes=[32, 32])
    agent = PPOAgent(net, {"clip_range": 0.2, "ent_coef": 0.01, "vf_coef": 0.5,
                           "max_grad_norm": 0.5, "target_kl": 0.02})
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)

    agent_ids = ["agent_0"]
    buffer = RolloutBuffer(n_steps=32, n_agents=1,
                           obs_dims={"agent_0": 18}, agent_ids=agent_ids)
    for step in range(32):
        buffer.add_batch(
            observations={"agent_0": np.random.randn(18).astype(np.float32)},
            actions={"agent_0": np.random.randint(0, 5)},
            rewards={"agent_0": np.random.randn()},
            dones={"agent_0": step == 31},
            log_probs={"agent_0": float(np.random.randn())},
            values={"agent_0": float(np.random.randn())},
        )
    buffer.compute_gae({"agent_0": 0.0}, {"agent_0": True})

    metrics = agent.update(optimizer, buffer, {"n_epochs": 2, "batch_size": 16})
    assert "policy_loss" in metrics
    assert "value_loss" in metrics


def test_trajectory_collector():
    collector = TrajectoryCollector(buffer_size=50)
    for i in range(10):
        collector.record_episode(
            trajectory_data={"transitions": [], "stats": {}, "length": 25},
            episode_metrics={"episode_length": 25, "agent_rewards": {"a0": float(-i), "a1": float(-i*0.5)},
                              "total_team_reward": float(-i*1.5)},
        )
    summary = collector.generate_summary(n_episodes=5, env_type="cooperative")
    assert "cooperative" in summary
    assert len(summary) > 100
    stats = collector.get_statistics()
    assert stats["total_episodes"] == 10


def test_cross_env_transfer():
    config = {"capacity": 100, "decay_rate": 0.95, "confidence_threshold": 0.3,
              "pattern_merge_threshold": 0.8, "min_frequency": 2, "trend_window": 10}

    source = EpisodicMemory(config)
    target = EpisodicMemory(config)

    fb = {"score": -0.5, "confidence": 0.9,
          "mistakes": [{"pattern": "collision", "description": "Agents collide", "severity": 0.8}]}
    for ep in range(10):
        source.store_feedback(fb, episode=ep)

    transfer = CrossEnvTransfer({"transfer_confidence_min": 0.3})
    report = transfer.transfer(source, target, "spread", "tag")

    assert report["transferred"] > 0
    assert len(target.entries) > 0


def test_reward_evolution():
    config = {
        "alpha_init": 0.3, "beta_init": 0.2,
        "alpha_min": 0.05, "alpha_max": 0.5,
        "beta_min": 0.05, "beta_max": 1.0,
        "alpha_decay": 0.99, "beta_growth": 1.01,
        "max_penalty": 2.0, "warmup_episodes": 10,
        "evolution_interval": 5,
    }
    engine = RewardEvolutionEngine(config)

    # Before warmup
    r1 = engine.compute_shaped_reward(1.0, 0.5, 0.3)
    assert r1 == 1.0

    # Activate
    engine.update(15, 0.5, 0.3)
    r2 = engine.compute_shaped_reward(1.0, 0.5, 0.3)
    assert r2 != 1.0

    # State save/load
    state = engine.get_state()
    engine2 = RewardEvolutionEngine(config)
    engine2.load_state(state)
    assert engine2.alpha == engine.alpha
    assert engine2.is_active == engine.is_active
