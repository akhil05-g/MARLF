"""Environment factory and registry for PettingZoo multi-agent environments."""

import gymnasium as gym
from typing import Dict, List, Optional, Tuple, Any


# Environment registry mapping names to modules
# NOTE: PettingZoo 1.26+ moved MPE to the standalone `mpe2` package
ENV_REGISTRY = {
    "simple_spread_v3": {
        "module": "mpe2.simple_spread_v3",
        "type": "cooperative",
        "description": "Agents must cooperate to cover all landmarks",
    },
    "simple_tag_v3": {
        "module": "mpe2.simple_tag_v3",
        "type": "competitive",
        "description": "Predators must catch prey agent",
    },
    "simple_reference_v3": {
        "module": "mpe2.simple_reference_v3",
        "type": "cooperative_communication",
        "description": "Agents communicate to navigate to targets",
    },
}


def create_env(env_name: str, max_cycles: int = 25, continuous_actions: bool = False, **kwargs):
    """Create a PettingZoo parallel environment.
    
    Args:
        env_name: Name from ENV_REGISTRY.
        max_cycles: Max steps per episode.
        continuous_actions: Whether to use continuous actions.
    
    Returns:
        PettingZoo parallel environment.
    """
    import importlib
    
    if env_name not in ENV_REGISTRY:
        raise ValueError(f"Unknown environment: {env_name}. Available: {list(ENV_REGISTRY.keys())}")
    
    module_path = ENV_REGISTRY[env_name]["module"]
    env_module = importlib.import_module(module_path)
    
    env = env_module.parallel_env(
        max_cycles=max_cycles,
        continuous_actions=continuous_actions,
        **kwargs,
    )
    return env


def get_env_info(env) -> Dict[str, Any]:
    """Extract observation and action space info from environment.
    
    Returns:
        Dict with agent_ids, obs_dims, action_dims, n_agents.
    """
    env.reset()
    agent_ids = env.agents[:]
    obs_dims = {}
    action_dims = {}
    
    for agent_id in agent_ids:
        obs_space = env.observation_space(agent_id)
        act_space = env.action_space(agent_id)
        
        if hasattr(obs_space, 'shape'):
            obs_dims[agent_id] = int(obs_space.shape[0])
        else:
            obs_dims[agent_id] = int(obs_space.n)
            
        if hasattr(act_space, 'n'):
            action_dims[agent_id] = int(act_space.n)
        else:
            action_dims[agent_id] = int(act_space.shape[0])
    
    return {
        "agent_ids": agent_ids,
        "obs_dims": obs_dims,
        "action_dims": action_dims,
        "n_agents": len(agent_ids),
    }


def get_env_type(env_name: str) -> str:
    """Get the type (cooperative/competitive) of an environment."""
    if env_name in ENV_REGISTRY:
        return ENV_REGISTRY[env_name]["type"]
    return "unknown"
