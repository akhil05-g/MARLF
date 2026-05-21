"""Visualize trained agents as GIF animation.

Usage:
    python scripts/visualize.py --checkpoint results/checkpoints/marlf/checkpoint_ep2700.pt
    python scripts/visualize.py --checkpoint latest --episodes 5
"""

import os
import sys
import argparse
import numpy as np
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def find_latest_checkpoint(ckpt_dir="results/checkpoints"):
    """Find the most recent checkpoint file."""
    ckpt_root = PROJECT_ROOT / ckpt_dir
    if not ckpt_root.exists():
        return None
    files = list(ckpt_root.rglob("checkpoint_ep*.pt"))
    if not files:
        return None
    return str(max(files, key=lambda f: f.stat().st_mtime))


def render_episode(env, networks, agent_ids, device, max_steps=50):
    """Run one episode and collect frames."""
    frames = []
    obs, _ = env.reset()

    for step in range(max_steps):
        # Render frame
        try:
            frame = env.render()
            if frame is not None:
                frames.append(frame)
        except Exception:
            pass

        # Get actions from policy
        actions = {}
        for aid in agent_ids:
            if aid not in obs:
                continue
            net = networks[aid]
            obs_t = torch.tensor(np.array(obs[aid], dtype=np.float32), device=device).unsqueeze(0)
            with torch.no_grad():
                action, _, _, _ = net.get_action_and_value(obs_t)
            actions[aid] = action.item()

        next_obs, rewards, terminations, truncations, infos = env.step(actions)

        all_done = all(terminations.get(a, False) or truncations.get(a, False) for a in agent_ids)
        if all_done:
            break
        obs = next_obs

    return frames


def save_gif(frames, output_path, fps=10):
    """Save frames as GIF using matplotlib."""
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation

    if not frames:
        print("No frames to save!")
        return

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.axis("off")

    ims = []
    for frame in frames:
        im = ax.imshow(frame, animated=True)
        ims.append([im])

    ani = animation.ArtistAnimation(fig, ims, interval=1000 // fps, blit=True, repeat=True)
    ani.save(str(output_path), writer="pillow", fps=fps)
    plt.close()
    print(f"  ✓ Saved GIF: {output_path} ({len(frames)} frames)")


def main():
    parser = argparse.ArgumentParser(description="Visualize trained MARLF agents")
    parser.add_argument("--checkpoint", type=str, default="latest", help="Checkpoint path or 'latest'")
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes to render")
    parser.add_argument("--output", type=str, default=None, help="Output GIF path")
    parser.add_argument("--fps", type=int, default=8, help="GIF frames per second")
    args = parser.parse_args()

    # Find checkpoint
    if args.checkpoint == "latest":
        ckpt_path = find_latest_checkpoint()
        if not ckpt_path:
            print("No checkpoints found! Run training first.")
            return
    else:
        ckpt_path = args.checkpoint

    print(f"\n🎬 Loading checkpoint: {ckpt_path}")

    # Load checkpoint
    from marlf.utils.io import load_checkpoint
    from marlf.utils.config import load_config
    from marlf.environments.env_factory import create_env, get_env_info
    from marlf.core.networks import MultiAgentNetworkManager

    checkpoint = load_checkpoint(ckpt_path, device="cpu")
    config = checkpoint["config"]
    device = "cpu"  # Render on CPU

    # Create environment with render mode
    env_cfg = config["environment"]
    env = create_env(
        env_cfg["name"],
        max_cycles=env_cfg.get("max_cycles", 25),
        continuous_actions=env_cfg.get("continuous_actions", False),
        render_mode="rgb_array",
    )
    env_info = get_env_info(env)
    agent_ids = env_info["agent_ids"]

    # Load networks
    net_manager = MultiAgentNetworkManager(
        agent_ids=agent_ids,
        obs_dims=env_info["obs_dims"],
        action_dims=env_info["action_dims"],
        config=config,
        device=device,
        parameter_sharing=True,
    )
    net_manager.load_state_dict(checkpoint["policy_state"])

    # Set eval mode
    for net in net_manager.get_unique_networks():
        net.eval()

    # Render episodes
    print(f"  Rendering {args.episodes} episodes...")
    all_frames = []
    for ep in range(args.episodes):
        frames = render_episode(env, net_manager.networks, agent_ids, device)
        all_frames.extend(frames)
        print(f"    Episode {ep + 1}: {len(frames)} frames")

    env.close()

    # Save GIF
    output_path = args.output or str(PROJECT_ROOT / "results" / "figures" / "agent_replay.gif")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    save_gif(all_frames, output_path, fps=args.fps)

    print(f"\n✅ Visualization complete!\n")


if __name__ == "__main__":
    main()
