"""Run FULL paper experiment suite — clean, isolated results.

Usage:
    python paper/scripts/run_experiments.py --quick     # ~2 hours (2 seeds, 100K steps)
    python paper/scripts/run_experiments.py             # ~12 hours (3 seeds, 500K steps)
    python paper/scripts/run_experiments.py --full      # ~24 hours (5 seeds, 1M steps)
    python paper/scripts/run_experiments.py --skip-transfer --skip-ablation  # Main only

All results are stored in paper/results_final/ — completely isolated
from demo training in results/.
"""

import sys
import os
import logging
import argparse
import json
import time
import shutil
from pathlib import Path
from copy import deepcopy

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Force UTF-8 output on Windows to prevent Unicode crashes
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from marlf.utils.config import load_config
from paper.experiments.runner import ExperimentRunner
from paper.experiments.ablation import AblationRunner
from paper.experiments.baselines import BASELINE_CONFIGS, get_baseline_config
from paper.experiments.metrics import MetricsComputer
from marlf.utils.io import save_results


def parse_args():
    parser = argparse.ArgumentParser(description="MARLF Full Paper Experiment Suite")
    parser.add_argument("--config", type=str, default=None,
                        help="Base config path (default: config/default.yaml)")
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: 100K steps, 2 seeds (~2 hours)")
    parser.add_argument("--full", action="store_true",
                        help="Full publication mode: 1M steps, 5 seeds (~24 hours)")
    parser.add_argument("--skip-ablation", action="store_true",
                        help="Skip ablation study")
    parser.add_argument("--skip-transfer", action="store_true",
                        help="Skip cross-environment transfer")
    parser.add_argument("--skip-baselines", action="store_true",
                        help="Skip baseline comparisons")
    parser.add_argument("--output-dir", type=str, default="paper/results_final",
                        help="Output directory (default: paper/results_final)")
    parser.add_argument("--clean", action="store_true",
                        help="Delete existing results before running")
    parser.add_argument("--no-shutdown", action="store_true", default=True,
                        help="Don't auto-shutdown PC after completion (default: no shutdown)")
    return parser.parse_args()


def setup_output_dir(output_dir: Path, clean: bool = False):
    """Create clean output directory structure."""
    if clean and output_dir.exists():
        shutil.rmtree(output_dir)
        print(f"  Cleaned existing results: {output_dir}")

    subdirs = ["checkpoints", "figures", "tables", "logs", "raw_data"]
    for d in subdirs:
        (output_dir / d).mkdir(parents=True, exist_ok=True)

    print(f"  Output directory: {output_dir}")
    for d in subdirs:
        print(f"    /{d}/")


def redirect_config_paths(config: dict, output_dir: Path) -> dict:
    """Redirect all output paths to isolated paper results folder."""
    config = deepcopy(config)
    config.setdefault("project", {})
    config["project"]["log_dir"] = str(output_dir / "logs")
    config["project"]["checkpoint_dir"] = str(output_dir / "checkpoints")
    config["project"]["figure_dir"] = str(output_dir / "figures")
    return config


def print_banner(text: str, char: str = "="):
    width = 70
    print(f"\n{char * width}")
    print(f"  {text}")
    print(f"{char * width}")


def format_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    total_start = time.time()

    # ── Setup output dir first so we can log to it ──
    setup_output_dir(output_dir, clean=args.clean)

    # ── Tee all terminal output to log file ──
    log_file = output_dir / "experiment_log.txt"

    class TeeLogger:
        """Duplicates stdout to both console and log file."""
        def __init__(self, filepath):
            self.terminal = sys.stdout
            self.log = open(filepath, "w", encoding="utf-8", errors="replace")
        def write(self, message):
            self.terminal.write(message)
            self.log.write(message)
            self.log.flush()
        def flush(self):
            self.terminal.flush()
            self.log.flush()
        def close(self):
            self.log.close()

    tee = TeeLogger(log_file)
    sys.stdout = tee
    sys.stderr = tee

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    # ── Banner ──
    if args.full:
        mode_str = "FULL PUBLICATION (1M steps, 5 seeds)"
    elif args.quick:
        mode_str = "QUICK (100K steps, 2 seeds)"
    else:
        mode_str = "STANDARD (500K steps, 3 seeds)"

    print_banner("MARLF: Full Paper Experiment Suite")
    print(f"  Mode:   {mode_str}")
    print(f"  Output: {output_dir.resolve()}")
    print(f"  Log:    {log_file.resolve()}")
    print(f"  Time:   {time.strftime('%Y-%m-%d %H:%M:%S')}")

    config = load_config(args.config)
    config = redirect_config_paths(config, output_dir)

    if args.quick:
        config["training"]["total_timesteps"] = 100_000
        config["experiment"]["seeds"] = [42, 123]
        config["experiment"]["n_seeds"] = 2
        config["llm"]["feedback_interval"] = 50
        config["reward"]["warmup_episodes"] = 100
        logging.info("QUICK MODE: 100K timesteps, 2 seeds")
    elif args.full:
        config["training"]["total_timesteps"] = 1_000_000
        config["experiment"]["seeds"] = [42, 123, 456, 789, 1337]
        config["experiment"]["n_seeds"] = 5
        config["reward"]["warmup_episodes"] = 300
        logging.info("FULL MODE: 1M timesteps, 5 seeds")
    
    all_results = {}
    phase_times = {}

    # ══════════════════════════════════════════════════════════════
    # PHASE 1: Main Experiments (3 envs × N seeds)
    # ══════════════════════════════════════════════════════════════
    print_banner("PHASE 1: Main Experiments (3 Environments)")

    envs = config.get("experiment", {}).get("environments", [
        "simple_spread_v3", "simple_tag_v3", "simple_reference_v3"
    ])

    # Speed up reference env — smaller network + fewer timesteps
    ref_overrides = {
        "simple_reference_v3": {
            "network": {"hidden_sizes": [128, 128]},
            "training": {"n_steps": 512, "lr": 5.0e-4, "total_timesteps": 300_000},
            "reward": {"warmup_episodes": 100},
        }
    }

    runner = ExperimentRunner(config)
    phase1_start = time.time()

    for env_name in envs:
        env_config = deepcopy(config)
        env_config["environment"]["name"] = env_name

        # Apply env-specific overrides
        if env_name in ref_overrides:
            for section, mods in ref_overrides[env_name].items():
                env_config.setdefault(section, {}).update(mods)

        env_start = time.time()
        print(f"\n  >> Training: {env_name}")
        try:
            result = runner.run_multi_seed(env_config, name_prefix=f"main_{env_name}")
            all_results[f"main_{env_name}"] = result
        except Exception as e:
            print(f"  [ERROR] {env_name} failed: {e}")
            all_results[f"main_{env_name}"] = {"error": str(e)}
        env_time = time.time() - env_start
        print(f"  << {env_name} complete ({format_time(env_time)})")
        # Incremental save after each env
        save_results(str(output_dir / "raw_data" / "main_results.json"), all_results)

    phase_times["main"] = time.time() - phase1_start
    print(f"\n  Phase 1 total: {format_time(phase_times['main'])}")

    # ══════════════════════════════════════════════════════════════
    # PHASE 2: Baseline Comparisons
    # ══════════════════════════════════════════════════════════════
    if not args.skip_baselines:
        print_banner("PHASE 2: Baseline Comparisons")
        phase2_start = time.time()

        # Run baselines on spread (primary env) for comparison
        baseline_env = "simple_spread_v3"
        baseline_results = {}

        for bl_name, bl_info in BASELINE_CONFIGS.items():
            bl_config = get_baseline_config(config, bl_name)
            bl_config = redirect_config_paths(bl_config, output_dir)
            bl_config["environment"]["name"] = baseline_env

            print(f"\n  >> Baseline: {bl_name} -- {bl_info['description']}")
            bl_start = time.time()
            try:
                result = runner.run_multi_seed(bl_config, name_prefix=f"baseline_{bl_name}")
                baseline_results[bl_name] = result
            except Exception as e:
                print(f"  [ERROR] {bl_name} failed: {e}")
                baseline_results[bl_name] = {"error": str(e)}
            print(f"  << {bl_name} complete ({format_time(time.time() - bl_start)})")
            # Incremental save
            save_results(str(output_dir / "raw_data" / "baseline_results.json"), baseline_results)

        all_results["baselines"] = baseline_results
        phase_times["baselines"] = time.time() - phase2_start
        print(f"\n  Phase 2 total: {format_time(phase_times['baselines'])}")

    # ══════════════════════════════════════════════════════════════
    # PHASE 3: Ablation Study
    # ══════════════════════════════════════════════════════════════
    if not args.skip_ablation:
        print_banner("PHASE 3: Ablation Study (7 configurations)")
        phase3_start = time.time()

        ablation_config = deepcopy(config)
        ablation_config = redirect_config_paths(ablation_config, output_dir)
        ablation_runner = AblationRunner(ablation_config)
        try:
            ablation_results = ablation_runner.run_all()
        except Exception as e:
            print(f"  [ERROR] Ablation study failed: {e}")
            ablation_results = {"error": str(e)}
        all_results["ablation"] = ablation_results

        # Generate LaTeX table
        latex_table = ablation_runner.generate_comparison_table()
        with open(output_dir / "tables" / "ablation_table.tex", "w") as f:
            f.write(latex_table)

        phase_times["ablation"] = time.time() - phase3_start
        save_results(str(output_dir / "raw_data" / "ablation_results.json"), ablation_results)
        print(f"\n  Phase 3 total: {format_time(phase_times['ablation'])}")

    # ══════════════════════════════════════════════════════════════
    # PHASE 4: Cross-Environment Transfer
    # ══════════════════════════════════════════════════════════════
    if not args.skip_transfer:
        print_banner("PHASE 4: Cross-Environment Transfer")
        phase4_start = time.time()

        transfer_config = deepcopy(config)
        transfer_config = redirect_config_paths(transfer_config, output_dir)
        transfer_results = runner.run_cross_env_transfer(transfer_config)
        all_results["transfer"] = transfer_results

        phase_times["transfer"] = time.time() - phase4_start
        save_results(str(output_dir / "raw_data" / "transfer_results.json"), transfer_results)
        print(f"\n  Phase 4 total: {format_time(phase_times['transfer'])}")

    # ══════════════════════════════════════════════════════════════
    # PHASE 5: Generate Figures, Tables, and Statistical Tests
    # ══════════════════════════════════════════════════════════════
    print_banner("PHASE 5: Generate Figures, Tables & Statistical Tests")

    try:
        from paper.visualization.plots import (
            plot_training_curves,
            plot_ablation_comparison,
            plot_reward_weights,
            plot_baseline_comparison,
            plot_per_agent_curves,
        )
        from paper.visualization.tables import (
            generate_main_results_table,
            generate_ablation_table,
            generate_transfer_table,
            generate_statistical_tests_table,
            generate_wall_clock_table,
        )

        fig_dir = str(output_dir / "figures")

        # Training curves per environment
        for env_key in [f"main_{e}" for e in envs]:
            if env_key in all_results:
                data = all_results[env_key]
                if "individual_results" in data:
                    reward_data = {"MARLF": {"rewards": [r["rewards"] for r in data["individual_results"]]}}
                    plot_training_curves(
                        reward_data,
                        f"{fig_dir}/training_{env_key}.png",
                        title=f"Training: {env_key.replace('main_', '')}",
                    )
                    print(f"  [OK] {env_key} training curve")

        # Baseline comparison overlay (ALL methods on one plot)
        if "baselines" in all_results and "main_simple_spread_v3" in all_results:
            main_data = all_results["main_simple_spread_v3"]
            bl_data = all_results["baselines"]
            plot_baseline_comparison(
                main_data, bl_data,
                f"{fig_dir}/baseline_comparison.png",
                env_name="Simple Spread v3",
            )
            print("  [OK] Baseline comparison overlay")

        # Per-agent curves (from first seed of spread)
        if "main_simple_spread_v3" in all_results:
            data = all_results["main_simple_spread_v3"]
            if "individual_results" in data and data["individual_results"]:
                first_seed = data["individual_results"][0]
                per_agent = first_seed.get("per_agent_rewards", {})
                if per_agent:
                    plot_per_agent_curves(
                        per_agent,
                        f"{fig_dir}/per_agent_curves.png",
                        title="Per-Agent Learning Curves (Simple Spread)",
                    )
                    print("  [OK] Per-agent learning curves")

        # Ablation comparison chart
        if "ablation" in all_results:
            plot_ablation_comparison(
                all_results["ablation"],
                f"{fig_dir}/ablation_comparison.png",
            )
            latex = generate_ablation_table(all_results["ablation"])
            with open(output_dir / "tables" / "ablation_table.tex", "w") as f:
                f.write(latex)
            print("  [OK] Ablation comparison + LaTeX table")

        # Main results table
        if any(k.startswith("main_") for k in all_results):
            latex = generate_main_results_table(all_results)
            with open(output_dir / "tables" / "main_results_table.tex", "w") as f:
                f.write(latex)
            print("  [OK] Main results LaTeX table")

        # Transfer table
        if "transfer" in all_results:
            latex = generate_transfer_table(all_results["transfer"])
            with open(output_dir / "tables" / "transfer_table.tex", "w") as f:
                f.write(latex)
            print("  [OK] Transfer LaTeX table")

        # Statistical significance tests
        if "baselines" in all_results and "main_simple_spread_v3" in all_results:
            method_final_rewards = {}
            # MARLF final rewards per seed
            main_data = all_results["main_simple_spread_v3"]
            if "individual_results" in main_data:
                method_final_rewards["marlf_full"] = [
                    r.get("final_reward", {}).get("mean", 0) if isinstance(r.get("final_reward"), dict)
                    else r.get("rewards", [0])[-1]
                    for r in main_data["individual_results"]
                ]
            # Baseline final rewards per seed
            for bl_name, bl_data in all_results["baselines"].items():
                if "individual_results" in bl_data:
                    method_final_rewards[bl_name] = [
                        r.get("final_reward", {}).get("mean", 0) if isinstance(r.get("final_reward"), dict)
                        else r.get("rewards", [0])[-1]
                        for r in bl_data["individual_results"]
                    ]

            if len(method_final_rewards) >= 2:
                stat_results = MetricsComputer.compute_statistical_tests(method_final_rewards)
                latex = generate_statistical_tests_table(stat_results)
                with open(output_dir / "tables" / "statistical_tests.tex", "w") as f:
                    f.write(latex)
                # Also save raw statistical results
                save_results(str(output_dir / "raw_data" / "statistical_tests.json"), stat_results)
                print("  [OK] Statistical significance tests table")

        # Wall-clock time comparison
        method_times = {}
        if "main_simple_spread_v3" in all_results:
            main_data = all_results["main_simple_spread_v3"]
            method_times["MARLF"] = {
                "wall_time": main_data.get("wall_time", 0),
                "total_episodes": main_data.get("total_episodes", 0),
                "steps_per_second": main_data.get("steps_per_second", 0),
            }
        if "baselines" in all_results:
            for bl_name, bl_data in all_results["baselines"].items():
                method_times[bl_name] = {
                    "wall_time": bl_data.get("wall_time", 0),
                    "total_episodes": bl_data.get("total_episodes", 0),
                    "steps_per_second": bl_data.get("steps_per_second", 0),
                }
        if method_times:
            latex = generate_wall_clock_table(method_times)
            with open(output_dir / "tables" / "wall_clock.tex", "w") as f:
                f.write(latex)
            print("  [OK] Wall-clock time comparison table")

    except Exception as e:
        print(f"  [WARN] Figure generation error: {e}")
        import traceback
        traceback.print_exc()
        print("  You can regenerate later with: python paper/scripts/generate_plots.py")

    # ══════════════════════════════════════════════════════════════
    # PHASE 6: Auto-Upgrade Demo Models
    # ══════════════════════════════════════════════════════════════
    print_banner("PHASE 6: Auto-Upgrade Demo Models")

    demo_ckpt_dir = PROJECT_ROOT / "results" / "checkpoints"
    paper_ckpt_dir = output_dir / "checkpoints"

    env_to_scenario = {
        "simple_spread_v3": "spread",
        "simple_tag_v3": "tag",
        "simple_reference_v3": "reference",
    }

    upgraded = 0
    for env_name, scenario in env_to_scenario.items():
        key = f"main_{env_name}"
        if key not in all_results:
            continue

        paper_best = all_results[key].get("final_reward", {}).get("mean", -999)

        # Check existing demo model
        demo_ckpt = demo_ckpt_dir / scenario / "latest.pt"
        existing_best = -999
        if demo_ckpt.exists():
            try:
                import torch
                ckpt = torch.load(demo_ckpt, map_location="cpu", weights_only=False)
                # best_reward may be at root level or under 'metrics'
                existing_best = ckpt.get("best_reward",
                                         ckpt.get("metrics", {}).get("best_reward", -999))
            except Exception:
                pass

        print(f"  {scenario:12s} | paper={paper_best:.3f} vs demo={existing_best:.3f}", end="")

        if paper_best > existing_best:
            # Find best paper checkpoint for this env
            best_ckpt = None
            best_reward = -999
            # Match dirs like main_simple_spread_v3_seed42/latest.pt
            for ckpt_file in paper_ckpt_dir.glob(f"*{env_name}*/latest.pt"):
                try:
                    ckpt_data = torch.load(ckpt_file, map_location="cpu", weights_only=False)
                    # best_reward may be at root level or under 'metrics'
                    r = ckpt_data.get("best_reward",
                                      ckpt_data.get("metrics", {}).get("best_reward", -999))
                    if r > best_reward:
                        best_reward = r
                        best_ckpt = ckpt_file
                except Exception:
                    continue

            if best_ckpt is None:
                # Fallback: search recursively for any matching checkpoint
                for ckpt_file in paper_ckpt_dir.glob(f"**/*{env_name}*/latest.pt"):
                    try:
                        ckpt_data = torch.load(ckpt_file, map_location="cpu", weights_only=False)
                        r = ckpt_data.get("best_reward",
                                          ckpt_data.get("metrics", {}).get("best_reward", -999))
                        if r > best_reward:
                            best_reward = r
                            best_ckpt = ckpt_file
                    except Exception:
                        continue

            if best_ckpt:
                dest = demo_ckpt_dir / scenario
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(best_ckpt, dest / "latest.pt")
                print(f" -> UPGRADED! ({best_reward:.3f})")
                upgraded += 1
            else:
                print(f" -> no checkpoint found")
        else:
            print(f" -> demo is better, kept")

    if upgraded > 0:
        print(f"\n  {upgraded} demo model(s) upgraded! Restart server to use new weights.")
    elif all(
        not list(paper_ckpt_dir.glob(f"*{env}*/latest.pt"))
        for env in env_to_scenario
    ):
        print(f"\n  WARNING: No paper checkpoints found in {paper_ckpt_dir}")
    else:
        print(f"\n  All demo models are already best.")

    # ══════════════════════════════════════════════════════════════
    # SAVE EVERYTHING
    # ══════════════════════════════════════════════════════════════
    save_results(str(output_dir / "all_results.json"), all_results)

    # Summary report
    total_time = time.time() - total_start
    print_banner("ALL EXPERIMENTS COMPLETE!", "=")
    print(f"  Total time:   {format_time(total_time)}")
    print(f"  Results:      {output_dir.resolve()}")
    print()
    print("  Phase Breakdown:")
    for phase, t in phase_times.items():
        print(f"    {phase:20s} {format_time(t)}")
    print()
    print("  Output Structure:")
    print(f"    {output_dir}/")
    print(f"      all_results.json       <- Complete experiment data")
    print(f"      raw_data/              <- Per-phase JSON results")
    print(f"      figures/               <- Publication-quality plots")
    print(f"      tables/                <- LaTeX tables (incl. p-values)")
    print(f"      checkpoints/           <- Model weights")
    print(f"      logs/                  <- Training logs")
    print()
    print("  Next steps:")
    print("    python paper/scripts/generate_plots.py --results paper/results_final/all_results.json")
    print()


if __name__ == "__main__":
    main()
