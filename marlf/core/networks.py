"""Actor-Critic neural networks for multi-agent PPO.

Implements shared and independent policy architectures with
orthogonal initialization for stable training.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical
from typing import Dict, List, Optional, Tuple


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
    """Initialize a linear layer with orthogonal weights.

    Args:
        layer: Linear layer to initialize.
        std: Standard deviation for orthogonal initialization.
        bias_const: Constant for bias initialization.

    Returns:
        Initialized layer.
    """
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def get_activation(name: str) -> nn.Module:
    """Get activation function by name."""
    activations = {
        "tanh": nn.Tanh,
        "relu": nn.ReLU,
        "gelu": nn.GELU,
        "elu": nn.ELU,
        "leaky_relu": nn.LeakyReLU,
    }
    if name not in activations:
        raise ValueError(f"Unknown activation: {name}. Choose from {list(activations.keys())}")
    return activations[name]()


class ActorCriticNetwork(nn.Module):
    """Actor-Critic network for PPO with separate actor and critic heads.

    Supports both shared backbone and independent architectures.

    Architecture:
        Shared backbone (optional):
            obs -> [shared_layers] -> features
        Actor:
            features -> [actor_layers] -> action_logits
        Critic:
            features -> [critic_layers] -> value
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: List[int] = [128, 128],
        activation: str = "tanh",
        orthogonal_init: bool = True,
        init_std: float = 1.0,
        shared_backbone: bool = False,
    ):
        """Initialize Actor-Critic network.

        Args:
            obs_dim: Observation space dimension.
            action_dim: Action space dimension (number of discrete actions).
            hidden_sizes: List of hidden layer sizes.
            activation: Activation function name.
            orthogonal_init: Whether to use orthogonal initialization.
            init_std: Standard deviation for output layer initialization.
            shared_backbone: Whether to share layers between actor and critic.
        """
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.shared_backbone = shared_backbone

        act_fn = get_activation(activation)
        init_fn = layer_init if orthogonal_init else lambda x, **kw: x

        if shared_backbone and len(hidden_sizes) > 1:
            # Shared feature extractor (all but last hidden layer)
            shared_layers = []
            in_dim = obs_dim
            for h_dim in hidden_sizes[:-1]:
                shared_layers.append(init_fn(nn.Linear(in_dim, h_dim)))
                shared_layers.append(get_activation(activation))
                in_dim = h_dim
            self.shared_net = nn.Sequential(*shared_layers)
            feature_dim = in_dim
        else:
            self.shared_net = None
            feature_dim = obs_dim

        # Actor network
        actor_layers = []
        in_dim = feature_dim
        actor_hidden = hidden_sizes if not shared_backbone else hidden_sizes[-1:]
        for h_dim in actor_hidden:
            actor_layers.append(init_fn(nn.Linear(in_dim, h_dim)))
            actor_layers.append(get_activation(activation))
            in_dim = h_dim
        actor_layers.append(init_fn(nn.Linear(in_dim, action_dim), std=0.01))
        self.actor = nn.Sequential(*actor_layers)

        # Critic network
        critic_layers = []
        in_dim = feature_dim
        critic_hidden = hidden_sizes if not shared_backbone else hidden_sizes[-1:]
        for h_dim in critic_hidden:
            critic_layers.append(init_fn(nn.Linear(in_dim, h_dim)))
            critic_layers.append(get_activation(activation))
            in_dim = h_dim
        critic_layers.append(init_fn(nn.Linear(in_dim, 1), std=init_std))
        self.critic = nn.Sequential(*critic_layers)

    def get_features(self, obs: torch.Tensor) -> torch.Tensor:
        """Extract shared features if using shared backbone."""
        if self.shared_net is not None:
            return self.shared_net(obs)
        return obs

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Compute state value.

        Args:
            obs: Observation tensor of shape (batch, obs_dim).

        Returns:
            Value tensor of shape (batch, 1).
        """
        features = self.get_features(obs)
        return self.critic(features)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        action_bias: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute action, log probability, entropy, and value.

        Args:
            obs: Observation tensor of shape (batch, obs_dim).
            action: Optional pre-selected action. If None, samples from policy.
            action_bias: Optional bias to add to logits (from LLM coordination).

        Returns:
            Tuple of (action, log_prob, entropy, value).
        """
        features = self.get_features(obs)
        logits = self.actor(features)

        # Apply action bias from LLM coordination (soft policy constraint)
        if action_bias is not None:
            logits = logits + action_bias

        dist = Categorical(logits=logits)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        value = self.critic(features)

        return action, log_prob, entropy, value.squeeze(-1)

    def get_action_probs(self, obs: torch.Tensor) -> torch.Tensor:
        """Get action probabilities for analysis/visualization.

        Args:
            obs: Observation tensor.

        Returns:
            Action probability tensor.
        """
        features = self.get_features(obs)
        logits = self.actor(features)
        return torch.softmax(logits, dim=-1)


class AttentionActorCriticNetwork(nn.Module):
    """Actor-Critic network with multi-head self-attention.

    Treats observation as a sequence of entity features (agents, landmarks)
    and applies self-attention to capture inter-entity relationships before
    feeding into actor/critic heads.

    Architecture:
        obs -> chunk into entity tokens -> positional encoding
        -> MultiHeadAttention -> LayerNorm -> pooling
        -> actor head -> action logits
        -> critic head -> value
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: List[int] = [128, 128],
        activation: str = "tanh",
        orthogonal_init: bool = True,
        init_std: float = 1.0,
        n_heads: int = 4,
        entity_dim: int = 0,
        shared_backbone: bool = False,  # ignored, kept for API compat
    ):
        """Initialize Attention Actor-Critic network.

        Args:
            obs_dim: Observation space dimension.
            action_dim: Action space dimension.
            hidden_sizes: Hidden layer sizes for heads.
            activation: Activation function name.
            orthogonal_init: Whether to use orthogonal initialization.
            init_std: Std for output layer init.
            n_heads: Number of attention heads.
            entity_dim: Dimension per entity. If 0, auto-detect.
        """
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        # Auto-detect entity dimension (MPE uses groups of 2 for positions)
        if entity_dim <= 0:
            # Try to split obs into equal-sized entities
            for ed in [4, 3, 2]:
                if obs_dim % ed == 0:
                    entity_dim = ed
                    break
            else:
                entity_dim = obs_dim  # Fallback: single token

        self.entity_dim = entity_dim
        self.n_entities = obs_dim // entity_dim
        self.leftover = obs_dim % entity_dim

        embed_dim = hidden_sizes[0]
        init_fn = layer_init if orthogonal_init else lambda x, **kw: x
        act_fn_name = activation

        # Entity embedding
        self.entity_embed = init_fn(nn.Linear(entity_dim, embed_dim))
        if self.leftover > 0:
            self.leftover_embed = init_fn(nn.Linear(self.leftover, embed_dim))

        # Positional encoding (learned)
        n_tokens = self.n_entities + (1 if self.leftover > 0 else 0)
        self.pos_encoding = nn.Parameter(torch.randn(1, n_tokens, embed_dim) * 0.02)

        # Self-attention
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=n_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(embed_dim)

        # Actor head
        actor_layers = []
        in_dim = embed_dim
        for h_dim in hidden_sizes[1:]:
            actor_layers.append(init_fn(nn.Linear(in_dim, h_dim)))
            actor_layers.append(get_activation(act_fn_name))
            in_dim = h_dim
        actor_layers.append(init_fn(nn.Linear(in_dim, action_dim), std=0.01))
        self.actor = nn.Sequential(*actor_layers)

        # Critic head
        critic_layers = []
        in_dim = embed_dim
        for h_dim in hidden_sizes[1:]:
            critic_layers.append(init_fn(nn.Linear(in_dim, h_dim)))
            critic_layers.append(get_activation(act_fn_name))
            in_dim = h_dim
        critic_layers.append(init_fn(nn.Linear(in_dim, 1), std=init_std))
        self.critic = nn.Sequential(*critic_layers)

    def _obs_to_tokens(self, obs: torch.Tensor) -> torch.Tensor:
        """Convert flat observation to entity tokens."""
        batch_size = obs.shape[0]
        tokens = []

        # Split into entity chunks
        main_obs = obs[:, :self.n_entities * self.entity_dim]
        entities = main_obs.view(batch_size, self.n_entities, self.entity_dim)
        tokens.append(self.entity_embed(entities))

        # Handle leftover dimensions
        if self.leftover > 0:
            leftover_obs = obs[:, self.n_entities * self.entity_dim:]
            leftover_token = self.leftover_embed(leftover_obs).unsqueeze(1)
            tokens.append(leftover_token)

        return torch.cat(tokens, dim=1)  # (batch, n_tokens, embed_dim)

    def get_features(self, obs: torch.Tensor) -> torch.Tensor:
        """Extract attention-based features from observation."""
        tokens = self._obs_to_tokens(obs) + self.pos_encoding

        # Self-attention
        attn_out, _ = self.attention(tokens, tokens, tokens)
        attn_out = self.attn_norm(attn_out + tokens)  # Residual + LayerNorm

        # Mean pooling over entities
        features = attn_out.mean(dim=1)  # (batch, embed_dim)
        return features

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Compute state value."""
        features = self.get_features(obs)
        return self.critic(features)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        action_bias: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute action, log probability, entropy, and value."""
        features = self.get_features(obs)
        logits = self.actor(features)

        if action_bias is not None:
            logits = logits + action_bias

        dist = Categorical(logits=logits)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        value = self.critic(features)

        return action, log_prob, entropy, value.squeeze(-1)

    def get_action_probs(self, obs: torch.Tensor) -> torch.Tensor:
        """Get action probabilities."""
        features = self.get_features(obs)
        logits = self.actor(features)
        return torch.softmax(logits, dim=-1)


class MultiAgentNetworkManager:
    """Manages networks for multiple agents.

    Supports parameter sharing (single network for all agents)
    and independent networks (separate network per agent).
    """

    def __init__(
        self,
        agent_ids: List[str],
        obs_dims: Dict[str, int],
        action_dims: Dict[str, int],
        config: Dict,
        device: str = "cpu",
        parameter_sharing: bool = True,
    ):
        """Initialize network manager.

        Args:
            agent_ids: List of agent identifiers.
            obs_dims: Observation dimension per agent.
            action_dims: Action dimension per agent.
            config: Network configuration dict.
            device: Torch device.
            parameter_sharing: Whether to share parameters across agents.
        """
        self.agent_ids = agent_ids
        self.device = device
        self.parameter_sharing = parameter_sharing
        self.networks: Dict[str, ActorCriticNetwork] = {}

        net_config = config.get("network", {})
        use_attention = net_config.get("use_attention", False)
        NetworkClass = AttentionActorCriticNetwork if use_attention else ActorCriticNetwork

        extra_kwargs = {}
        if use_attention:
            extra_kwargs["n_heads"] = net_config.get("n_heads", 4)
            extra_kwargs["entity_dim"] = net_config.get("entity_dim", 0)

        if parameter_sharing:
            # All agents share one network (must have same obs/action dims)
            obs_dim = list(obs_dims.values())[0]
            action_dim = list(action_dims.values())[0]
            shared_net = NetworkClass(
                obs_dim=obs_dim,
                action_dim=action_dim,
                hidden_sizes=net_config.get("hidden_sizes", [128, 128]),
                activation=net_config.get("activation", "tanh"),
                orthogonal_init=net_config.get("orthogonal_init", True),
                init_std=net_config.get("init_std", 1.0),
                shared_backbone=net_config.get("shared_backbone", False),
                **extra_kwargs,
            ).to(device)
            for agent_id in agent_ids:
                self.networks[agent_id] = shared_net
        else:
            # Independent networks per agent
            for agent_id in agent_ids:
                net = NetworkClass(
                    obs_dim=obs_dims[agent_id],
                    action_dim=action_dims[agent_id],
                    hidden_sizes=net_config.get("hidden_sizes", [128, 128]),
                    activation=net_config.get("activation", "tanh"),
                    orthogonal_init=net_config.get("orthogonal_init", True),
                    init_std=net_config.get("init_std", 1.0),
                    shared_backbone=net_config.get("shared_backbone", False),
                    **extra_kwargs,
                ).to(device)
                self.networks[agent_id] = net

    def get_network(self, agent_id: str) -> ActorCriticNetwork:
        """Get network for a specific agent."""
        return self.networks[agent_id]

    def get_unique_networks(self) -> List[ActorCriticNetwork]:
        """Get list of unique networks (handles parameter sharing)."""
        seen = set()
        unique = []
        for net in self.networks.values():
            net_id = id(net)
            if net_id not in seen:
                seen.add(net_id)
                unique.append(net)
        return unique

    def get_all_parameters(self) -> List[torch.nn.Parameter]:
        """Get all unique parameters for optimizer."""
        params = []
        seen = set()
        for net in self.networks.values():
            net_id = id(net)
            if net_id not in seen:
                seen.add(net_id)
                params.extend(net.parameters())
        return params

    def state_dict(self) -> Dict:
        """Get state dicts of all unique networks."""
        result = {}
        seen = set()
        for agent_id, net in self.networks.items():
            net_id = id(net)
            if net_id not in seen:
                seen.add(net_id)
                result[agent_id] = net.state_dict()
        return result

    def load_state_dict(self, state: Dict):
        """Load state dicts into networks."""
        for agent_id, sd in state.items():
            if agent_id in self.networks:
                self.networks[agent_id].load_state_dict(sd)
