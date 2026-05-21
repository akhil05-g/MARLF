"""Environment registry with metadata for all supported environments."""

from typing import Any, Dict

ENV_REGISTRY = {
    "simple_spread_v3": {
        "module": "pettingzoo.mpe.simple_spread_v3",
        "type": "cooperative",
        "description": "N agents must cooperate to cover N landmarks through movement",
        "default_agents": 3,
        "observation_dim": 18,  # Varies by n_agents
        "action_dim": 5,  # [no_action, left, right, down, up]
        "difficulty": "medium",
        "reward_type": "dense_negative",  # Negative distance-based
        "paper_section": "Cooperative task with continuous state space",
    },
    "simple_tag_v3": {
        "module": "pettingzoo.mpe.simple_tag_v3",
        "type": "competitive",
        "description": "Predator agents must catch a faster prey agent",
        "default_agents": 4,  # 3 adversaries + 1 good
        "observation_dim": 16,
        "action_dim": 5,
        "difficulty": "hard",
        "reward_type": "sparse",
        "paper_section": "Competitive task with adversarial dynamics",
    },
    "simple_reference_v3": {
        "module": "pettingzoo.mpe.simple_reference_v3",
        "type": "cooperative_communication",
        "description": "Agents communicate via signals to navigate to target landmarks",
        "default_agents": 2,
        "observation_dim": 21,
        "action_dim": 50,  # Movement (5) × Communication (10)
        "difficulty": "hard",
        "reward_type": "dense_negative",
        "paper_section": "Communication task requiring coordination via language",
    },
}


def get_env_metadata(env_name: str) -> Dict[str, Any]:
    """Get metadata for an environment."""
    if env_name not in ENV_REGISTRY:
        raise ValueError(f"Unknown env: {env_name}. Available: {list(ENV_REGISTRY.keys())}")
    return ENV_REGISTRY[env_name]


def get_all_envs():
    """Get list of all environment names."""
    return list(ENV_REGISTRY.keys())


def get_env_description(env_name: str) -> str:
    """Get human-readable description."""
    meta = get_env_metadata(env_name)
    return (
        f"{env_name}: {meta['description']} "
        f"[{meta['type']}, {meta['default_agents']} agents, "
        f"difficulty={meta['difficulty']}]"
    )
