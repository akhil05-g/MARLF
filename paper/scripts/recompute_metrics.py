"""Recompute all metrics from saved training logs and regenerate tables.

This fixes:
  P0: Convergence metric (broken threshold for negative rewards)
  P0: Sample efficiency → Mean Reward (was misleading)
  P0: Ablation caption (5→3 seeds) — already fixed in .tex
  P1: Add Welch's t-test for statistical significance
  
No re-training needed — reads existing logs only.

Usage:
    python paper/scripts/recompute_metrics.py
"""

import sys
import json
import numpy as np
from pathlib import Path
from scipy import stats as sp_stats

# Force UTF-8 on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

LOG_DIR = PROJECT_ROOT / "paper" / "results_final" / "logs"
OUTPUT_DIR = PROJECT_ROOT / "paper" / "results_final"


# ── Fixed metrics ──────────────────────────────────────────────────

def convergence_episode(rewards: list, window: int = 50, patience: int = 200,
                        threshold_cv: float = 0.05) -> int:
    """Detect convergence: episode where rolling mean stabilizes.
    
    Returns the first episode where the coefficient of variation of the
    trailing `window` rewards stays below `threshold_cv` for the next
    `patience` episodes.  Returns -1 if never converged.
    """
    if len(rewards) < window + patience:
        return -1
    
    rolling = np.convolve(rewards, np.ones(window) / window, mode='valid')
    
    for i in range(len(rolling) - patience):
        segment = rolling[i:i + patience]
        mean_seg = np.mean(segment)
        if abs(mean_seg) < 1e-8:
            continue
        cv = np.std(segment) / abs(mean_seg)
        if cv < threshold_cv:
            return i + window  # episode number
    return -1


def compute_metrics_from_rewards(rewards: list) -> dict:
    """Compute all metrics from a reward list."""
    rewards = [float(r) for r in rewards]
    n = len(rewards)
    
    # Final reward (last 100 episodes)
    last100 = rewards[-100:] if n >= 100 else rewards
    final_reward = {"mean": float(np.mean(last100)), "std": float(np.std(last100))}
    
    # Best reward
    best_reward = float(max(rewards)) if rewards else 0.0
    
    # Convergence (fixed)
    conv_ep = convergence_episode(rewards)
    
    # Stability = CV of last 100 episodes (lower = more stable)
    stability = float(np.std(last100) / abs(np.mean(last100))) if abs(np.mean(last100)) > 1e-8 else float('inf')
    
    # Mean reward (was misleadingly called "sample efficiency")
    mean_reward = float(np.mean(rewards))
    
    return {
        "final_reward": final_reward,
        "best_reward": best_reward,
        "convergence_episode": conv_ep,
        "stability": stability,
        "mean_reward": mean_reward,
        "total_episodes": n,
    }


def load_rewards_from_log(log_dir: Path) -> list:
    """Load reward history from a training log directory."""
    metrics_file = log_dir / "metrics.json"
    if not metrics_file.exists():
        return []
    with open(metrics_file) as f:
        data = json.load(f)
    if isinstance(data, list):
        return [ep.get("mean_reward", 0) for ep in data]
    return []


def welch_ttest(group_a: list, group_b: list) -> dict:
    """Welch's t-test between two groups of final rewards."""
    if len(group_a) < 2 or len(group_b) < 2:
        return {"t_stat": 0, "p_value": 1.0, "significant": False}
    t_stat, p_val = sp_stats.ttest_ind(group_a, group_b, equal_var=False)
    return {
        "t_stat": float(t_stat),
        "p_value": float(p_val),
        "significant": p_val < 0.05,
    }


# ── Recompute everything ──────────────────────────────────────────

def recompute_experiment_group(prefix: str, envs_or_names: list) -> dict:
    """Recompute metrics for a group of experiments."""
    results = {}
    
    for name in envs_or_names:
        seed_results = []
        final_rewards_per_seed = []
        
        # Find all seed directories for this experiment
        pattern = f"{prefix}{name}_seed*"
        seed_dirs = sorted(LOG_DIR.glob(pattern))
        
        if not seed_dirs:
            # Try without prefix
            seed_dirs = sorted(LOG_DIR.glob(f"{name}_seed*"))
        
        for seed_dir in seed_dirs:
            rewards = load_rewards_from_log(seed_dir)
            if rewards:
                metrics = compute_metrics_from_rewards(rewards)
                seed_results.append(metrics)
                final_rewards_per_seed.append(metrics["final_reward"]["mean"])
        
        if seed_results:
            # Aggregate across seeds
            agg = {
                "final_reward": {
                    "mean": float(np.mean([r["final_reward"]["mean"] for r in seed_results])),
                    "std": float(np.std([r["final_reward"]["mean"] for r in seed_results])),
                },
                "best_reward": {
                    "mean": float(np.mean([r["best_reward"] for r in seed_results])),
                    "std": float(np.std([r["best_reward"] for r in seed_results])),
                },
                "convergence_episode": {
                    "mean": float(np.mean([r["convergence_episode"] for r in seed_results])),
                    "std": float(np.std([r["convergence_episode"] for r in seed_results])),
                },
                "stability": {
                    "mean": float(np.mean([r["stability"] for r in seed_results])),
                    "std": float(np.std([r["stability"] for r in seed_results])),
                },
                "mean_reward": {
                    "mean": float(np.mean([r["mean_reward"] for r in seed_results])),
                    "std": float(np.std([r["mean_reward"] for r in seed_results])),
                },
                "seeds": [int(d.name.split("seed")[-1]) for d in seed_dirs],
                "individual_final_rewards": final_rewards_per_seed,
            }
            results[name] = agg
            
    return results


def main():
    print("=" * 70)
    print("  RECOMPUTING METRICS FROM SAVED LOGS (no retraining)")
    print("=" * 70)
    
    # ── Main experiments ──
    print("\n── Main Experiments ──")
    main_envs = ["simple_spread_v3", "simple_tag_v3", "simple_reference_v3"]
    main_results = recompute_experiment_group("main_", main_envs)
    
    for name, data in main_results.items():
        conv = data["convergence_episode"]["mean"]
        conv_str = f"ep {conv:.0f}" if conv > 0 else "not converged"
        print(f"  main_{name}:")
        print(f"    Final Reward = {data['final_reward']['mean']:.3f} ± {data['final_reward']['std']:.3f}")
        print(f"    Convergence  = {conv_str}")
        print(f"    Stability    = {data['stability']['mean']:.4f}")
        print(f"    Mean Reward  = {data['mean_reward']['mean']:.3f}")
    
    # ── Baselines ──
    print("\n── Baselines ──")
    baseline_names = ["ppo_baseline", "mappo_baseline", "mappo_llm_stateless", "marlf_full"]
    baseline_results = recompute_experiment_group("baseline_", baseline_names)
    
    for name, data in baseline_results.items():
        conv = data["convergence_episode"]["mean"]
        conv_str = f"ep {conv:.0f}" if conv > 0 else "not converged"
        print(f"  {name}:")
        print(f"    Final Reward = {data['final_reward']['mean']:.3f} ± {data['final_reward']['std']:.3f}")
        print(f"    Convergence  = {conv_str}")
    
    # ── Ablation ──
    print("\n── Ablation ──")
    ablation_names = ["full_marlf", "no_memory", "no_llm", "no_reward_evolution",
                      "no_noise_filter", "no_intrinsic", "no_coordination"]
    ablation_results = recompute_experiment_group("ablation_", ablation_names)
    
    for name, data in ablation_results.items():
        conv = data["convergence_episode"]["mean"]
        conv_str = f"ep {conv:.0f}" if conv > 0 else "not converged"
        print(f"  {name}:")
        print(f"    Final Reward = {data['final_reward']['mean']:.3f} ± {data['final_reward']['std']:.3f}")
        print(f"    Convergence  = {conv_str}")
    
    # ── Statistical significance (MARLF vs each baseline) ──
    print("\n── Statistical Significance (Welch's t-test) ──")
    marlf_spread_key = "simple_spread_v3"
    if marlf_spread_key in main_results:
        marlf_finals = main_results[marlf_spread_key]["individual_final_rewards"]
        for bl_name, bl_data in baseline_results.items():
            bl_finals = bl_data["individual_final_rewards"]
            test = welch_ttest(marlf_finals, bl_finals)
            sig_str = "✓ SIGNIFICANT" if test["significant"] else "✗ not significant"
            print(f"  MARLF vs {bl_name}: t={test['t_stat']:.3f}, p={test['p_value']:.4f} → {sig_str}")
    
    # ── Save recomputed results ──
    recomputed = {
        "main": {f"main_{k}": v for k, v in main_results.items()},
        "baselines": baseline_results,
        "ablation": ablation_results,
    }
    
    out_file = OUTPUT_DIR / "raw_data" / "recomputed_metrics.json"
    with open(out_file, "w") as f:
        json.dump(recomputed, f, indent=2, default=str)
    print(f"\n  Saved: {out_file}")
    
    # ── Regenerate tables ──
    print("\n── Regenerating LaTeX Tables ──")
    generate_fixed_main_table(main_results, baseline_results)
    generate_fixed_ablation_table(ablation_results)
    print("\n  Done! All tables regenerated with fixed metrics.")


# ── LaTeX table generators ──────────────────────────────────────────

def _fmt(val, fmt=".2f"):
    """Format a metric dict as mean±std."""
    if isinstance(val, dict):
        m, s = val.get("mean", 0), val.get("std", 0)
        if fmt == ".0f":
            if m < 0:
                return "--"
            return f"${m:{fmt}}$"
        return f"${m:{fmt}}\\pm{s:{fmt}}$"
    return f"${val:{fmt}}$"


def _conv_fmt(val):
    """Format convergence: episode number or dash."""
    if isinstance(val, dict):
        m = val.get("mean", -1)
    else:
        m = val
    if m < 0:
        return "$\\text{N/C}$"
    return f"${m:.0f}$"


def _row(label, data):
    """Build a single table row."""
    return (f"{label} & {_fmt(data['final_reward'])} & "
            f"{_conv_fmt(data['convergence_episode'])} & "
            f"{_fmt(data['stability'], '.3f')} & "
            f"{_fmt(data['mean_reward'])} \\\\")


def generate_fixed_main_table(main_results, baseline_results):
    """Generate the fixed main results table."""
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Main Results (mean $\\pm$ std over 3 seeds). "
        "Panel~A compares methods on Simple Spread; "
        "Panel~B shows MARLF generalization across environments.}",
        "\\label{tab:main_results}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        " & \\textbf{Method / Environment} & \\textbf{Final Reward} & "
        "\\textbf{Conv. Ep.} & \\textbf{Stability (CV)} & \\textbf{Mean Reward} \\\\",
        "\\midrule",
    ]
    
    # Panel A: Method comparison on Spread
    n_methods = 1 + len(baseline_results)
    lines.append(f"\\multirow{{{n_methods}}}{{*}}"
                 "{\\rotatebox[origin=c]{90}{\\textbf{Spread}}}")
    
    spread = main_results.get("simple_spread_v3", {})
    lines.append(" & " + _row("\\textbf{MARLF (Ours)}", spread))
    
    bl_labels = {
        "ppo_baseline": "PPO",
        "mappo_baseline": "MAPPO",
        "mappo_llm_stateless": "MAPPO + LLM (Stateless)",
        "marlf_full": "MARLF (Baseline Run)",
    }
    for key, label in bl_labels.items():
        if key in baseline_results:
            lines.append(" & " + _row(label, baseline_results[key]))
    
    lines.append("\\midrule")
    
    # Panel B: MARLF across environments
    env_labels = {
        "simple_spread_v3": "Simple Spread (Cooperative)",
        "simple_tag_v3": "Simple Tag (Competitive)",
        "simple_reference_v3": "Simple Reference (Cooperative)",
    }
    env_data = [(k, l) for k, l in env_labels.items() if k in main_results]
    lines.append(f"\\multirow{{{len(env_data)}}}{{*}}"
                 "{\\rotatebox[origin=c]{90}{\\textbf{MARLF}}}")
    for key, label in env_data:
        lines.append(" & " + _row(label, main_results[key]))
    
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    
    table_file = OUTPUT_DIR / "tables" / "main_results_table.tex"
    with open(table_file, "w") as f:
        f.write("\n".join(lines))
    print(f"  ✓ {table_file}")


def generate_fixed_ablation_table(ablation_results):
    """Generate the fixed ablation table."""
    lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Ablation Study Results (Simple Spread, mean $\\pm$ std over 3 seeds)}",
        "\\label{tab:ablation}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "\\textbf{Configuration} & \\textbf{Final Reward} & "
        "\\textbf{Conv. Ep.} & \\textbf{Stability (CV)} & \\textbf{Mean Reward} \\\\",
        "\\midrule",
    ]
    
    name_labels = {
        "full_marlf": "Full MARLF",
        "no_memory": "w/o Memory",
        "no_llm": "w/o LLM Feedback",
        "no_reward_evolution": "w/o Reward Evolution",
        "no_noise_filter": "w/o Noise Filter",
        "no_intrinsic": "w/o Intrinsic Reward",
        "no_coordination": "w/o Coordination",
    }
    
    for key, label in name_labels.items():
        if key in ablation_results:
            lines.append(_row(label, ablation_results[key]))
    
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    
    table_file = OUTPUT_DIR / "tables" / "ablation_table.tex"
    with open(table_file, "w") as f:
        f.write("\n".join(lines))
    print(f"  ✓ {table_file}")


if __name__ == "__main__":
    main()
