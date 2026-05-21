"""Publication-quality plotting for MARLF experiments.

Generates all figures needed for the paper:
- Training curves with confidence intervals
- Baseline comparisons (ALL methods on one plot)
- Per-agent learning curves
- Ablation study plots
- Memory evolution visualization
- Reward weight (α/β) evolution
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Any, Dict, List, Optional

# Publication style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 16,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "figure.figsize": (8, 5),
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

COLORS = sns.color_palette("husl", 12)
METHOD_COLORS = {
    "full_marlf": COLORS[0],
    "marlf_full": COLORS[0],
    "MARLF": COLORS[0],
    "no_memory": COLORS[1],
    "no_llm": COLORS[2],
    "no_reward_evolution": COLORS[3],
    "no_noise_filter": COLORS[4],
    "no_intrinsic": COLORS[5],
    "no_coordination": COLORS[6],
    "mappo_baseline": COLORS[7],
    "MAPPO": COLORS[7],
    "mappo_llm_stateless": COLORS[8],
    "MAPPO+LLM": COLORS[8],
    "ppo_baseline": COLORS[9],
    "PPO": COLORS[9],
    "ppo_basic": COLORS[10],
    "PPO (Basic)": COLORS[10],
}


def smooth(values: List[float], window: int = 20) -> np.ndarray:
    """Apply moving average smoothing."""
    if len(values) < window:
        return np.array(values)
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def plot_training_curves(
    results: Dict[str, Dict],
    save_path: str,
    title: str = "Training Curves",
    smooth_window: int = 20,
):
    """Plot training curves with confidence intervals across seeds.

    Args:
        results: Dict of method_name -> {rewards: [[seed1], [seed2], ...]}
        save_path: Path to save the figure.
        title: Plot title.
        smooth_window: Smoothing window size.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    for method, data in results.items():
        reward_curves = data.get("rewards", [])
        if not reward_curves:
            continue

        # Align lengths
        min_len = min(len(r) for r in reward_curves)
        aligned = [r[:min_len] for r in reward_curves]
        smoothed = [smooth(r, smooth_window) for r in aligned]
        min_smooth = min(len(s) for s in smoothed)
        smoothed = [s[:min_smooth] for s in smoothed]

        mean_curve = np.mean(smoothed, axis=0)
        std_curve = np.std(smoothed, axis=0)

        color = METHOD_COLORS.get(method, COLORS[0])
        label = method.replace("_", " ").title()

        ax.plot(mean_curve, label=label, color=color, linewidth=2)
        ax.fill_between(
            range(len(mean_curve)),
            mean_curve - std_curve,
            mean_curve + std_curve,
            alpha=0.2, color=color,
        )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Mean Reward")
    ax.set_title(title)
    ax.legend(loc="best", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    sns.despine()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


def plot_baseline_comparison(
    main_results: Dict[str, Dict],
    baseline_results: Dict[str, Dict],
    save_path: str,
    env_name: str = "simple_spread_v3",
    smooth_window: int = 20,
):
    """Plot ALL methods on one training curve for direct comparison.

    Args:
        main_results: MARLF results with individual seed rewards.
        baseline_results: Dict of baseline_name -> results with individual seed rewards.
        save_path: Path to save the figure.
        env_name: Environment name for title.
        smooth_window: Smoothing window.
    """
    fig, ax = plt.subplots(figsize=(12, 7))

    all_methods = {}

    # Add MARLF
    if "individual_results" in main_results:
        all_methods["MARLF"] = {
            "rewards": [r["rewards"] for r in main_results["individual_results"]]
        }

    # Add baselines
    label_map = {
        "ppo_baseline": "PPO",
        "ppo_basic": "PPO (Basic)",
        "mappo_baseline": "MAPPO",
        "mappo_llm_stateless": "MAPPO+LLM",
        "marlf_full": "MARLF (Baseline)",
    }
    for bl_name, bl_data in baseline_results.items():
        if "individual_results" in bl_data:
            label = label_map.get(bl_name, bl_name)
            all_methods[label] = {
                "rewards": [r["rewards"] for r in bl_data["individual_results"]]
            }

    # Plot each method
    for method, data in all_methods.items():
        reward_curves = data["rewards"]
        if not reward_curves:
            continue

        min_len = min(len(r) for r in reward_curves)
        aligned = [r[:min_len] for r in reward_curves]
        smoothed = [smooth(r, smooth_window) for r in aligned]
        min_smooth = min(len(s) for s in smoothed)
        smoothed = [s[:min_smooth] for s in smoothed]

        mean_curve = np.mean(smoothed, axis=0)
        std_curve = np.std(smoothed, axis=0)

        color = METHOD_COLORS.get(method, COLORS[0])
        linestyle = "--" if "Basic" in method else "-"

        ax.plot(mean_curve, label=method, color=color, linewidth=2, linestyle=linestyle)
        ax.fill_between(
            range(len(mean_curve)),
            mean_curve - std_curve,
            mean_curve + std_curve,
            alpha=0.15, color=color,
        )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Mean Reward")
    ax.set_title(f"Method Comparison: {env_name}")
    ax.legend(loc="best", framealpha=0.9, ncol=2)
    ax.grid(True, alpha=0.3)
    sns.despine()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


def plot_per_agent_curves(
    per_agent_rewards: Dict[str, List[float]],
    save_path: str,
    title: str = "Per-Agent Learning Curves",
    smooth_window: int = 30,
):
    """Plot individual agent reward curves on the same figure.

    Args:
        per_agent_rewards: Dict of agent_id -> reward history.
        save_path: Path to save the figure.
        title: Plot title.
        smooth_window: Smoothing window.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    agent_colors = sns.color_palette("Set2", len(per_agent_rewards))

    for i, (agent_id, rewards) in enumerate(per_agent_rewards.items()):
        if not rewards:
            continue
        smoothed = smooth(rewards, smooth_window)
        label = agent_id.replace("_", " ").title()
        ax.plot(smoothed, label=label, color=agent_colors[i], linewidth=2)
        ax.plot(rewards, alpha=0.1, color=agent_colors[i], linewidth=0.5)

    ax.set_xlabel("Episode")
    ax.set_ylabel("Agent Reward")
    ax.set_title(title)
    ax.legend(loc="best", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    sns.despine()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


def plot_ablation_comparison(
    ablation_results: Dict[str, Dict],
    save_path: str,
    metric: str = "final_reward",
):
    """Plot ablation study bar chart.

    Args:
        ablation_results: Dict of ablation_name -> aggregated results.
        save_path: Path to save figure.
        metric: Which metric to plot.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    names = []
    means = []
    stds = []

    for name, result in ablation_results.items():
        metric_data = result.get(metric, {})
        names.append(name.replace("_", " ").title())
        means.append(metric_data.get("mean", 0))
        stds.append(metric_data.get("std", 0))

    x = np.arange(len(names))
    colors = [METHOD_COLORS.get(n, COLORS[0]) for n in ablation_results.keys()]

    bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, alpha=0.85, edgecolor="black", linewidth=0.5)

    # Highlight the full MARLF bar
    for i, name in enumerate(ablation_results.keys()):
        if "full" in name:
            bars[i].set_edgecolor("red")
            bars[i].set_linewidth(2)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(f"Ablation Study: {metric.replace('_', ' ').title()}")
    ax.grid(True, axis="y", alpha=0.3)
    sns.despine()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


def plot_reward_weights(
    alpha_history: List[float],
    beta_history: List[float],
    save_path: str,
):
    """Plot α/β weight evolution over training."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(alpha_history, color=COLORS[0], linewidth=2)
    ax1.set_xlabel("Update Step")
    ax1.set_ylabel("α (LLM Score Weight)")
    ax1.set_title("LLM Feedback Weight Evolution")
    ax1.grid(True, alpha=0.3)

    ax2.plot(beta_history, color=COLORS[1], linewidth=2)
    ax2.set_xlabel("Update Step")
    ax2.set_ylabel("β (Memory Penalty Weight)")
    ax2.set_title("Memory Penalty Weight Evolution")
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Dynamic Reward Weight Evolution (Novel Contribution)", fontsize=14, y=1.02)
    sns.despine()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


def plot_memory_evolution(
    memory_stats_history: List[Dict],
    save_path: str,
):
    """Plot memory module statistics over training."""
    if not memory_stats_history:
        return

    episodes = range(len(memory_stats_history))
    n_entries = [s.get("total_entries", 0) for s in memory_stats_history]
    active = [s.get("active_patterns", 0) for s in memory_stats_history]
    penalty = [s.get("total_penalty", 0) for s in memory_stats_history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(episodes, n_entries, color=COLORS[0], linewidth=2)
    axes[0].set_title("Total Memory Entries")
    axes[0].set_xlabel("Episode")

    axes[1].plot(episodes, active, color=COLORS[1], linewidth=2)
    axes[1].set_title("Active Patterns")
    axes[1].set_xlabel("Episode")

    axes[2].plot(episodes, penalty, color=COLORS[2], linewidth=2)
    axes[2].set_title("Total Memory Penalty")
    axes[2].set_xlabel("Episode")

    for ax in axes:
        ax.grid(True, alpha=0.3)
    sns.despine()

    fig.suptitle("Episodic Memory Evolution", fontsize=14)
    fig.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


def plot_cross_env_transfer(
    baseline_rewards: List[float],
    transfer_rewards: List[float],
    source_env: str,
    target_env: str,
    save_path: str,
):
    """Plot cross-environment transfer comparison."""
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(smooth(baseline_rewards), label=f"Without Transfer", color=COLORS[6], linewidth=2, linestyle="--")
    ax.plot(smooth(transfer_rewards), label=f"With Transfer ({source_env}→{target_env})", color=COLORS[0], linewidth=2)

    ax.set_xlabel("Episode")
    ax.set_ylabel("Mean Reward")
    ax.set_title(f"Cross-Environment Transfer: {source_env} → {target_env}")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    sns.despine()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
