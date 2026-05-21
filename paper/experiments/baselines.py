"""Baseline experiment configurations for comparison.

Defines baseline models:
- PPO Basic (smaller network — original PPO reference)
- PPO (parameter-sharing, SAME network as MARLF)
- MAPPO (multi-agent PPO, no LLM, SAME network as MARLF)
- MAPPO + LLM (LLM feedback but stateless, no memory)
- MARLF (full system — our method)

KEY FIX: Baselines now use the SAME network architecture as MARLF
([256, 128] + attention, same lr/ent_coef). The old baselines used
[128, 128] without attention, meaning MARLF had an unfair advantage
from network capacity alone — not from the LLM/memory system.
"""

from copy import deepcopy
from typing import Any, Dict, List


BASELINE_CONFIGS = {
    "ppo_basic": {
        "description": "Independent PPO with small network (original reference)",
        "modifications": {
            "llm": {"feedback_interval": 999999, "coordination_interval": 999999},
            "reward": {
                "alpha_init": 0.0, "alpha_max": 0.0,
                "beta_init": 0.0, "beta_max": 0.0,
                "warmup_episodes": 999999,
            },
            "memory": {"capacity": 0},
            "noise_filter": {"enabled": False},
            "intrinsic_motivation": {"enabled": False},
            "network": {"hidden_sizes": [128, 128], "use_attention": False},
            "training": {"lr": 3.0e-4, "ent_coef": 0.01},
        },
    },
    "ppo_baseline": {
        "description": "Independent PPO with SAME network as MARLF (fair comparison)",
        "modifications": {
            "llm": {"feedback_interval": 999999, "coordination_interval": 999999},
            "reward": {
                "alpha_init": 0.0, "alpha_max": 0.0,
                "beta_init": 0.0, "beta_max": 0.0,
                "warmup_episodes": 999999,
            },
            "memory": {"capacity": 0},
            "noise_filter": {"enabled": False},
            "intrinsic_motivation": {"enabled": False},
            # SAME architecture as MARLF for fair comparison
        },
    },
    "mappo_baseline": {
        "description": "Multi-agent PPO with SAME network, no LLM components",
        "modifications": {
            "llm": {"feedback_interval": 999999, "coordination_interval": 999999},
            "reward": {
                "alpha_init": 0.0, "alpha_max": 0.0,
                "beta_init": 0.0, "beta_max": 0.0,
                "warmup_episodes": 999999,
            },
            "memory": {"capacity": 0},
            "noise_filter": {"enabled": False},
            "intrinsic_motivation": {"enabled": False},
            # SAME architecture as MARLF for fair comparison
        },
    },
    "mappo_llm_stateless": {
        "description": "MAPPO + LLM feedback but NO memory (stateless LLM)",
        "modifications": {
            "memory": {"capacity": 0, "confidence_threshold": 999},
            "reward": {"beta_init": 0.0, "beta_max": 0.0},
            # SAME architecture as MARLF for fair comparison
        },
    },
    "marlf_full": {
        "description": "Full MARLF system (our method)",
        "modifications": {},
    },
}


def get_baseline_config(base_config: Dict, baseline_name: str) -> Dict:
    """Get configuration for a specific baseline.

    Args:
        base_config: Base configuration dict.
        baseline_name: Name of the baseline.

    Returns:
        Modified config for this baseline.
    """
    if baseline_name not in BASELINE_CONFIGS:
        raise ValueError(f"Unknown baseline: {baseline_name}. "
                         f"Available: {list(BASELINE_CONFIGS.keys())}")

    config = deepcopy(base_config)
    mods = BASELINE_CONFIGS[baseline_name]["modifications"]

    for section, updates in mods.items():
        if section not in config:
            config[section] = {}
        config[section].update(updates)

    return config


def get_all_baselines() -> List[str]:
    """Get list of all available baseline names."""
    return list(BASELINE_CONFIGS.keys())
