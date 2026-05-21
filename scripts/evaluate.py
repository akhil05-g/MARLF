"""Evaluation script for trained MARLF models.

Usage:
    python scripts/evaluate.py --checkpoint results/checkpoints/marlf_train/checkpoint_ep1000.pt
    python scripts/evaluate.py --checkpoint path/to/ckpt --episodes 100 --env simple_tag_v3
"""

import sys
import logging
import argparse
import json
import numpy as np
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from marlf.core.networks import ActorCriticNetwork, MultiAgentNetworkManager
from marlf.environments.env_factory import create_env, get_env_info
from marlf.utils.io import load_checkpoint


def compute_eval_metrics(rewards: list) -> dict:
    """Compute evaluation metrics inline (no paper package dependency)."""
    if not rewards:
        return {"final_reward": {"mean": 0, "std": 0}, "best_reward": 0,
                "stability": 0, "sample_efficiency": 0, "total_episodes": 0}
    last = rewards[-100:]
    mean_r = float(np.mean(last))
    std_r = float(np.std(last))
    stability = float(std_r / abs(mean_r)) if abs(mean_r) > 1e-8 else float(std_r)
    _trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
    auc = float(_trapz(rewards) / len(rewards))
    return {
        "final_reward": {"mean": mean_r, "std": std_r},
        "best_reward": float(max(rewards)),
        "stability": stability,
        "sample_efficiency": auc,
        "total_episodes": len(rewards),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="MARLF Evaluation")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--episodes", type=int, default=50, help="Number of eval episodes")
    parser.add_argument("--env", type=str, default=None, help="Environment override")
    parser.add_argument("--render", action="store_true", help="Render environment")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    return parser.parse_args()


def evaluate(checkpoint_path: str, n_episodes: int = 50, env_name: str = None,
             render: bool = False) -> dict:
    """Evaluate a trained checkpoint.

    Args:
        checkpoint_path: Path to the checkpoint file.
        n_episodes: Number of episodes to evaluate.
        env_name: Environment name override.
        render: Whether to render.

    Returns:
        Evaluation metrics dictionary.
    """
    # Load checkpoint
    ckpt = load_checkpoint(checkpoint_path)
    config = ckpt["config"]
    device = "cpu"

    # Override environment if requested
    if env_name:
        config["environment"]["name"] = env_name

    # Create environment
    env = create_env(
        config["environment"]["name"],
        max_cycles=config["environment"].get("max_cycles", 25),
        continuous_actions=config["environment"].get("continuous_actions", False),
    )
    env_info = get_env_info(env)
    agent_ids = env_info["agent_ids"]

    # Rebuild networks
    net_manager = MultiAgentNetworkManager(
        agent_ids=agent_ids,
        obs_dims=env_info["obs_dims"],
        action_dims=env_info["action_dims"],
        config=config,
        device=device,
        parameter_sharing=True,
    )
    net_manager.load_state_dict(ckpt["policy_state"])

    # Set to eval mode
    for net in net_manager.get_unique_networks():
        net.eval()

    # Evaluate
    episode_rewards = []
    episode_lengths = []

    for ep in range(n_episodes):
        obs, _ = env.reset()
        ep_reward = {aid: 0.0 for aid in agent_ids}
        ep_length = 0
        done = False

        while not done:
            actions = {}
            for aid in agent_ids:
                if aid not in obs:
                    continue
                network = net_manager.get_network(aid)
                obs_t = torch.tensor(np.array(obs[aid], dtype=np.float32), device=device).unsqueeze(0)
                with torch.no_grad():
                    action, _, _, _ = network.get_action_and_value(obs_t)
                actions[aid] = action.item()

            obs, rewards, terminations, truncations, infos = env.step(actions)

            for aid in agent_ids:
                if aid in rewards:
                    ep_reward[aid] += rewards[aid]
            ep_length += 1

            done = all(terminations.get(a, False) or truncations.get(a, False) for a in agent_ids)

        mean_reward = np.mean(list(ep_reward.values()))
        episode_rewards.append(mean_reward)
        episode_lengths.append(ep_length)

        if (ep + 1) % 10 == 0:
            print(f"Episode {ep+1}/{n_episodes}: reward={mean_reward:.3f}")

    # Compute metrics
    metrics = compute_eval_metrics(episode_rewards)
    metrics["mean_length"] = float(np.mean(episode_lengths))
    metrics["checkpoint"] = checkpoint_path
    metrics["environment"] = config["environment"]["name"]
    metrics["n_episodes"] = n_episodes

    return metrics


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO)

    print("\n" + "=" * 60)
    print("  MARLF Evaluation")
    print("=" * 60)

    metrics = evaluate(
        checkpoint_path=args.checkpoint,
        n_episodes=args.episodes,
        env_name=args.env,
        render=args.render,
    )

    print("\n" + "=" * 60)
    print("  Evaluation Results")
    print("=" * 60)
    print(f"  Environment:    {metrics['environment']}")
    print(f"  Episodes:       {metrics['n_episodes']}")
    print(f"  Mean Reward:    {metrics['final_reward']['mean']:.4f} ± {metrics['final_reward']['std']:.4f}")
    print(f"  Best Reward:    {metrics['best_reward']:.4f}")
    print(f"  Mean Length:    {metrics['mean_length']:.1f}")
    print(f"  Stability:      {metrics['stability']:.4f}")
    print(f"  Sample Eff.:    {metrics['sample_efficiency']:.4f}")
    print("=" * 60)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
