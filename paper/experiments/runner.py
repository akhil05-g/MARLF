"""Experiment runner — orchestrates full experiment suites.

Runs training across multiple seeds, environments, and configurations.
Collects and aggregates all results for paper-ready analysis.
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from copy import deepcopy

import numpy as np

from marlf.core.trainer import MAPPOTrainer
from paper.experiments.metrics import MetricsComputer
from marlf.memory.cross_env_transfer import CrossEnvTransfer
from marlf.utils.config import load_config
from marlf.utils.seed import set_global_seed
from marlf.utils.io import save_results

logger = logging.getLogger(__name__)


class ExperimentRunner:
    """Runs complete experiment suites for the paper.

    Supports:
    - Multi-seed runs for statistical significance
    - Multi-environment evaluation
    - Cross-environment transfer experiments
    - Automatic metrics computation and aggregation
    """

    def __init__(self, base_config: Dict[str, Any]):
        self.base_config = base_config
        self.results: Dict[str, Any] = {}
        self.metrics_computer = MetricsComputer()

    def run_single(self, config: Dict, experiment_name: str) -> Dict[str, Any]:
        """Run a single training experiment.

        Args:
            config: Full configuration dictionary.
            experiment_name: Name for this experiment.

        Returns:
            Results dictionary with metrics.
        """
        logger.info(f"=== Starting experiment: {experiment_name} ===")
        start = time.time()

        trainer = MAPPOTrainer(config, experiment_name=experiment_name)
        train_results = trainer.train()

        # Compute metrics from training logger
        rewards = [m.get("mean_reward", 0) for m in trainer.training_logger.metrics_history]
        metrics = MetricsComputer.compute_all(rewards)
        metrics.update(train_results)
        metrics["wall_time"] = time.time() - start

        logger.info(
            f"=== {experiment_name} complete: "
            f"final_reward={metrics['final_reward']['mean']:.3f}, "
            f"episodes={metrics['total_episodes']} ==="
        )

        return {"metrics": metrics, "rewards": rewards, "config": config}

    def run_multi_seed(
        self, config: Dict, name_prefix: str, seeds: Optional[List[int]] = None
    ) -> Dict[str, Any]:
        """Run experiment across multiple seeds.

        Args:
            config: Base configuration.
            name_prefix: Experiment name prefix.
            seeds: List of seeds. If None, uses config defaults.

        Returns:
            Aggregated results with mean/std across seeds.
        """
        if seeds is None:
            seeds = config.get("experiment", {}).get("seeds", [42, 123, 456, 789, 1024])

        all_results = []
        for i, seed in enumerate(seeds):
            cfg = deepcopy(config)
            cfg["project"]["seed"] = seed
            name = f"{name_prefix}_seed{seed}"

            logger.info(f"--- Seed {i+1}/{len(seeds)}: {seed} ---")
            result = self.run_single(cfg, name)
            all_results.append(result)

        # Aggregate metrics across seeds
        aggregated = self._aggregate_results(all_results)
        aggregated["individual_results"] = all_results
        aggregated["seeds"] = seeds

        return aggregated

    def run_cross_env_transfer(self, config: Dict) -> Dict[str, Any]:
        """Run cross-environment transfer experiment.

        Trains on first env, transfers memory, trains on second env.
        Compares with and without transfer.

        Returns:
            Transfer experiment results.
        """
        envs = config.get("experiment", {}).get("environments", [
            "simple_spread_v3", "simple_tag_v3"
        ])

        if len(envs) < 2:
            logger.warning("Need at least 2 environments for transfer experiment")
            return {}

        source_env = envs[0]
        target_env = envs[1]
        transfer_module = CrossEnvTransfer(config["memory"])

        # 1. Train on source environment
        source_config = deepcopy(config)
        source_config["environment"]["name"] = source_env
        logger.info(f"Training on source environment: {source_env}")
        source_trainer = MAPPOTrainer(source_config, f"transfer_source_{source_env}")
        source_trainer.train()
        source_memory = source_trainer.get_memory()

        # 2. Train on target WITHOUT transfer (baseline)
        target_config = deepcopy(config)
        target_config["environment"]["name"] = target_env
        logger.info(f"Training baseline on target: {target_env} (no transfer)")
        baseline_trainer = MAPPOTrainer(target_config, f"transfer_baseline_{target_env}")
        baseline_trainer.train()
        baseline_rewards = [m.get("mean_reward", 0) for m in baseline_trainer.training_logger.metrics_history]

        # 3. Train on target WITH transfer
        logger.info(f"Training on target: {target_env} (with transfer from {source_env})")
        transfer_trainer = MAPPOTrainer(target_config, f"transfer_with_{source_env}_to_{target_env}")
        # Transfer memory
        transfer_report = transfer_module.transfer(
            source_memory=source_memory,
            target_memory=transfer_trainer.get_memory(),
            source_env=source_env,
            target_env=target_env,
        )
        transfer_trainer.train()
        transfer_rewards = [m.get("mean_reward", 0) for m in transfer_trainer.training_logger.metrics_history]

        # Compute generalization score
        baseline_final = MetricsComputer.final_reward(baseline_rewards)["mean"]
        transfer_final = MetricsComputer.final_reward(transfer_rewards)["mean"]
        gen_score = MetricsComputer.generalization_score(
            source_final=0, target_final=transfer_final, target_baseline=baseline_final
        )

        return {
            "source_env": source_env,
            "target_env": target_env,
            "transfer_report": transfer_report,
            "baseline_final_reward": baseline_final,
            "transfer_final_reward": transfer_final,
            "generalization_score": gen_score,
            "baseline_metrics": MetricsComputer.compute_all(baseline_rewards),
            "transfer_metrics": MetricsComputer.compute_all(transfer_rewards),
        }

    def _aggregate_results(self, results: List[Dict]) -> Dict[str, Any]:
        """Aggregate metrics across multiple runs."""
        all_metrics = [r["metrics"] for r in results]

        # Collect scalar metrics
        agg = {}
        for key in ["convergence_speed", "stability", "sample_efficiency", "best_reward"]:
            values = [m.get(key, 0) for m in all_metrics if m.get(key) is not None]
            if values:
                agg[key] = {"mean": float(np.mean(values)), "std": float(np.std(values))}

        # Final reward aggregation
        final_means = [m.get("final_reward", {}).get("mean", 0) for m in all_metrics]
        agg["final_reward"] = {
            "mean": float(np.mean(final_means)),
            "std": float(np.std(final_means)),
        }

        return agg

    def save(self, path: str):
        """Save all experiment results."""
        save_results(path, self.results)
