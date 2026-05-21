"""Multi-seed experiment runner.

Runs training across multiple seeds and generates comparison plots.

Usage:
    python scripts/run_seeds.py
    python scripts/run_seeds.py --seeds 42 123 456 --timesteps 200000
    python scripts/run_seeds.py --env simple_tag_v3 --seeds 3
"""

import os
import sys
import time
import json
import argparse
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def run_single_seed(env, timesteps, seed, name_prefix, extra_args=None):
    """Run a single training seed as subprocess."""
    exp_name = f"{name_prefix}_seed{seed}"
    cmd = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "train.py"),
        "--env", env,
        "--timesteps", str(timesteps),
        "--seed", str(seed),
        "--name", exp_name,
    ]
    if extra_args:
        cmd.extend(extra_args)

    print(f"\n{'=' * 50}")
    print(f"  Seed {seed} — {exp_name}")
    print(f"{'=' * 50}")

    start = time.time()
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    elapsed = time.time() - start

    print(f"  Completed in {elapsed:.0f}s (exit code: {result.returncode})")
    return {
        "seed": seed,
        "name": exp_name,
        "elapsed": elapsed,
        "success": result.returncode == 0,
    }


def aggregate_results(log_root, name_prefix, seeds):
    """Aggregate metrics across seeds."""
    all_final_rewards = []
    all_metrics = []

    for seed in seeds:
        exp_name = f"{name_prefix}_seed{seed}"
        metrics_path = log_root / exp_name / "metrics.json"
        if metrics_path.exists():
            with open(metrics_path) as f:
                metrics = json.load(f)
            all_metrics.append(metrics)
            if metrics:
                last_100 = [m.get("mean_reward", 0) for m in metrics[-100:]]
                import numpy as np
                all_final_rewards.append(np.mean(last_100))

    if all_final_rewards:
        import numpy as np
        mean = np.mean(all_final_rewards)
        std = np.std(all_final_rewards)
        print(f"\n{'=' * 50}")
        print(f"  AGGREGATED RESULTS ({len(all_final_rewards)} seeds)")
        print(f"{'=' * 50}")
        print(f"  Final Reward: {mean:.3f} ± {std:.3f}")
        print(f"  Per seed: {[f'{r:.3f}' for r in all_final_rewards]}")
        print(f"{'=' * 50}\n")

        # Save aggregate
        agg_path = log_root / f"{name_prefix}_aggregate.json"
        with open(agg_path, "w") as f:
            json.dump({
                "mean_reward": float(mean),
                "std_reward": float(std),
                "per_seed": all_final_rewards,
                "n_seeds": len(all_final_rewards),
            }, f, indent=2)
        print(f"  ✓ Saved: {agg_path}")

    return all_metrics


def main():
    parser = argparse.ArgumentParser(description="Multi-seed experiment runner")
    parser.add_argument("--env", type=str, default="simple_spread_v3", help="Environment name")
    parser.add_argument("--timesteps", type=int, default=200000, help="Timesteps per run")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456], help="Random seeds")
    parser.add_argument("--prefix", type=str, default=None, help="Experiment name prefix")
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM (baseline PPO)")
    args = parser.parse_args()

    name_prefix = args.prefix or f"marlf_{args.env}"
    extra_args = []
    if args.no_llm:
        name_prefix = f"baseline_{args.env}"
        extra_args.extend(["--feedback-interval", "999999"])  # effectively disable

    print(f"\n🚀 Multi-Seed Runner")
    print(f"  Environment: {args.env}")
    print(f"  Timesteps: {args.timesteps:,}")
    print(f"  Seeds: {args.seeds}")
    print(f"  Total runs: {len(args.seeds)}")

    total_start = time.time()
    results = []

    for seed in args.seeds:
        r = run_single_seed(args.env, args.timesteps, seed, name_prefix, extra_args)
        results.append(r)

    total_elapsed = time.time() - total_start

    # Summary
    successes = sum(1 for r in results if r["success"])
    print(f"\n{'=' * 50}")
    print(f"  ALL RUNS COMPLETE")
    print(f"  Success: {successes}/{len(results)}")
    print(f"  Total time: {total_elapsed:.0f}s ({total_elapsed / 60:.1f} min)")
    print(f"{'=' * 50}")

    # Aggregate and plot
    log_root = PROJECT_ROOT / "results" / "logs"
    all_metrics = aggregate_results(log_root, name_prefix, args.seeds)

    # Auto-plot comparison
    if all_metrics:
        log_dirs = [str(log_root / f"{name_prefix}_seed{s}") for s in args.seeds
                    if (log_root / f"{name_prefix}_seed{s}" / "metrics.json").exists()]
        if log_dirs:
            from scripts.auto_plot import auto_plot
            auto_plot(log_dirs, str(PROJECT_ROOT / "results" / "figures"))


if __name__ == "__main__":
    main()
