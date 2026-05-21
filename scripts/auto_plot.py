"""Auto-plot: Generate publication-quality plots from training metrics.

Usage:
    python scripts/auto_plot.py
    python scripts/auto_plot.py --log-dir results/logs/marlf_train
    python scripts/auto_plot.py --compare results/logs/marlf_train results/logs/baseline_ppo
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def smooth(values, window=20):
    """Exponential moving average smoothing."""
    if len(values) < 2:
        return values
    smoothed = [values[0]]
    alpha = 2 / (window + 1)
    for v in values[1:]:
        smoothed.append(alpha * v + (1 - alpha) * smoothed[-1])
    return smoothed


def load_metrics(log_dir):
    """Load metrics.json from a log directory."""
    metrics_path = Path(log_dir) / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"No metrics.json found at {metrics_path}")
    with open(metrics_path) as f:
        return json.load(f)


def plot_reward_curve(metrics_list, labels, save_dir):
    """Plot reward curves with smoothing."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    colors = ["#4FC3F7", "#FF8A65", "#81C784", "#CE93D8", "#FFD54F"]

    for i, (metrics, label) in enumerate(zip(metrics_list, labels)):
        episodes = [m["episode"] for m in metrics]
        rewards = [m.get("mean_reward", 0) for m in metrics]
        color = colors[i % len(colors)]

        ax.plot(episodes, rewards, alpha=0.15, color=color, linewidth=0.5)
        ax.plot(episodes, smooth(rewards, 30), color=color, linewidth=2, label=label)

    ax.set_xlabel("Episode", fontsize=12)
    ax.set_ylabel("Mean Reward", fontsize=12)
    ax.set_title("Training Reward Curve", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = Path(save_dir) / "reward_curve.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved: {path}")


def plot_weight_evolution(metrics, save_dir):
    """Plot α/β weight evolution over training."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    # Extract from episode-level metrics (logged by trainer)
    episodes = [m["episode"] for m in metrics]

    # Try to find alpha/beta in metrics
    alphas = [m.get("alpha", None) for m in metrics]
    betas = [m.get("beta", None) for m in metrics]

    if all(a is None for a in alphas):
        print("  ⚠ No α/β data found in metrics — skipping weight plot")
        return

    alphas = [a for a in alphas if a is not None]
    betas = [b for b in betas if b is not None]
    eps_alpha = episodes[:len(alphas)]
    eps_beta = episodes[:len(betas)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(eps_alpha, alphas, color="#4FC3F7", linewidth=2)
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("α (LLM Weight)")
    ax1.set_title("LLM Influence (α) — Should Decay", fontweight="bold")
    ax1.grid(True, alpha=0.3)

    ax2.plot(eps_beta, betas, color="#FF8A65", linewidth=2)
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("β (Memory Weight)")
    ax2.set_title("Memory Penalty (β) — Should Grow", fontweight="bold")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = Path(save_dir) / "weight_evolution.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved: {path}")


def plot_training_summary(metrics, save_dir):
    """Plot 4-panel training summary."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    episodes = [m["episode"] for m in metrics]
    rewards = [m.get("mean_reward", 0) for m in metrics]
    team_rewards = [m.get("total_team_reward", 0) for m in metrics]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel 1: Reward curve
    ax = axes[0, 0]
    ax.plot(episodes, rewards, alpha=0.2, color="#4FC3F7")
    ax.plot(episodes, smooth(rewards, 30), color="#4FC3F7", linewidth=2)
    ax.set_title("Mean Reward", fontweight="bold")
    ax.set_xlabel("Episode")
    ax.grid(True, alpha=0.3)

    # Panel 2: Team reward
    ax = axes[0, 1]
    ax.plot(episodes, team_rewards, alpha=0.2, color="#81C784")
    ax.plot(episodes, smooth(team_rewards, 30), color="#81C784", linewidth=2)
    ax.set_title("Total Team Reward", fontweight="bold")
    ax.set_xlabel("Episode")
    ax.grid(True, alpha=0.3)

    # Panel 3: Reward distribution (histogram of last 100 episodes)
    ax = axes[1, 0]
    last_rewards = rewards[-min(100, len(rewards)):]
    ax.hist(last_rewards, bins=20, color="#CE93D8", alpha=0.7, edgecolor="white")
    ax.axvline(np.mean(last_rewards), color="red", linestyle="--", label=f"Mean: {np.mean(last_rewards):.2f}")
    ax.set_title("Reward Distribution (Last 100 Episodes)", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 4: Rolling statistics
    ax = axes[1, 1]
    window = 50
    if len(rewards) > window:
        rolling_mean = [np.mean(rewards[max(0, i - window):i + 1]) for i in range(len(rewards))]
        rolling_std = [np.std(rewards[max(0, i - window):i + 1]) for i in range(len(rewards))]
        ax.plot(episodes, rolling_mean, color="#FFD54F", linewidth=2, label="Rolling Mean")
        ax.fill_between(episodes,
                        [m - s for m, s in zip(rolling_mean, rolling_std)],
                        [m + s for m, s in zip(rolling_mean, rolling_std)],
                        alpha=0.2, color="#FFD54F")
    ax.set_title(f"Rolling Mean ± Std (window={window})", fontweight="bold")
    ax.set_xlabel("Episode")
    ax.legend()
    ax.grid(True, alpha=0.3)

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle("MARLF Training Summary", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = Path(save_dir) / "training_summary.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved: {path}")


def auto_plot(log_dirs, save_dir=None):
    """Main auto-plot function."""
    if save_dir is None:
        save_dir = PROJECT_ROOT / "results" / "figures"
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n📊 Auto-plotting from {len(log_dirs)} run(s)...\n")

    all_metrics = []
    labels = []
    for d in log_dirs:
        try:
            m = load_metrics(d)
            all_metrics.append(m)
            labels.append(Path(d).name)
            print(f"  Loaded {len(m)} episodes from {d}")
        except FileNotFoundError as e:
            print(f"  ⚠ {e}")

    if not all_metrics:
        print("No metrics found!")
        return

    # Generate plots
    plot_reward_curve(all_metrics, labels, save_dir)
    plot_training_summary(all_metrics[0], save_dir)
    plot_weight_evolution(all_metrics[0], save_dir)

    print(f"\n✅ All plots saved to {save_dir}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auto-plot training results")
    parser.add_argument("--log-dir", nargs="+", default=None, help="Log directories to plot")
    parser.add_argument("--save-dir", default=None, help="Output directory for plots")
    parser.add_argument("--compare", nargs="+", default=None, help="Compare multiple runs")
    args = parser.parse_args()

    if args.compare:
        log_dirs = args.compare
    elif args.log_dir:
        log_dirs = args.log_dir
    else:
        # Auto-detect most recent run
        log_root = PROJECT_ROOT / "results" / "logs"
        if log_root.exists():
            dirs = sorted([d for d in log_root.iterdir() if d.is_dir()], key=lambda d: d.stat().st_mtime)
            log_dirs = [str(dirs[-1])] if dirs else []
        else:
            log_dirs = []

    if log_dirs:
        auto_plot(log_dirs, args.save_dir)
    else:
        print("No log directories found. Run training first!")
