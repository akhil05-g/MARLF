"""Logging utilities for TensorBoard and console output."""

import os
import json
import time
import logging
from pathlib import Path
from typing import Any, Dict, Optional
from datetime import datetime

import numpy as np


class TrainingLogger:
    """Unified logger for TensorBoard, console, and file logging.

    Supports:
    - TensorBoard scalar/histogram logging
    - Console progress output
    - JSON metrics file for post-hoc analysis
    - Optional W&B integration
    """

    def __init__(
        self,
        log_dir: str,
        experiment_name: str,
        config: Dict[str, Any],
        use_tensorboard: bool = True,
        use_wandb: bool = False,
        wandb_project: Optional[str] = None,
        wandb_entity: Optional[str] = None,
        verbose: int = 1,
    ):
        self.log_dir = Path(log_dir) / experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose
        self.start_time = time.time()
        self.step = 0
        self.episode = 0
        self.metrics_history = []

        # File logger
        self._setup_file_logger()

        # Save config
        with open(self.log_dir / "config.json", "w") as f:
            json.dump(config, f, indent=2, default=str)

        # TensorBoard
        self.tb_writer = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb_writer = SummaryWriter(log_dir=str(self.log_dir / "tensorboard"))
            except Exception as e:
                logging.warning(f"TensorBoard not available ({e.__class__.__name__}). Training will continue without it.")

        # W&B
        self.wandb_run = None
        if use_wandb:
            try:
                import wandb
                self.wandb_run = wandb.init(
                    project=wandb_project or "marlf",
                    entity=wandb_entity,
                    config=config,
                    name=experiment_name,
                    dir=str(self.log_dir),
                )
            except ImportError:
                logging.warning("W&B not available. Install with: pip install wandb")

    def _setup_file_logger(self):
        """Configure file-based logging."""
        self.file_logger = logging.getLogger(f"marlf.{id(self)}")
        self.file_logger.setLevel(logging.DEBUG)
        handler = logging.FileHandler(self.log_dir / "training.log")
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        self.file_logger.addHandler(handler)

    def log_scalar(self, tag: str, value: float, step: Optional[int] = None):
        """Log a scalar value."""
        step = step or self.step
        if self.tb_writer:
            self.tb_writer.add_scalar(tag, value, step)
        if self.wandb_run:
            import wandb
            wandb.log({tag: value}, step=step)

    def log_scalars(self, tag_value_dict: Dict[str, float], step: Optional[int] = None):
        """Log multiple scalar values at once."""
        for tag, value in tag_value_dict.items():
            self.log_scalar(tag, value, step)

    def log_episode(self, metrics: Dict[str, float]):
        """Log end-of-episode metrics with full detail."""
        self.episode += 1
        metrics["episode"] = self.episode
        metrics["wall_time"] = time.time() - self.start_time
        self.metrics_history.append(metrics)

        # TensorBoard
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self.log_scalar(f"episode/{key}", value, self.episode)

        # File logger — full detail every episode
        self.file_logger.info(
            f"EP {self.episode} | "
            f"reward={metrics.get('mean_reward', 0):.3f} | "
            f"a={metrics.get('alpha', 0):.4f} | "
            f"b={metrics.get('beta', 0):.4f} | "
            f"mem={metrics.get('memory_count', 0)} | "
            f"llm_score={metrics.get('llm_score', 0):.3f}"
        )

        # Console — every 10 episodes
        if self.verbose >= 1 and self.episode % 10 == 0:
            elapsed = time.time() - self.start_time
            reward_str = f"{metrics.get('mean_reward', 0):.3f}"
            alpha_str = f"{metrics.get('alpha', 0):.3f}"
            beta_str = f"{metrics.get('beta', 0):.3f}"
            mem_str = f"{metrics.get('memory_count', 0)}"
            print(
                f"Episode {self.episode:>6d} | "
                f"Reward: {reward_str:>8s} | "
                f"a={alpha_str} b={beta_str} | "
                f"Mem: {mem_str:>3s} | "
                f"Time: {elapsed:.0f}s"
            )

        # Periodic auto-save (crash safety)
        if self.episode % 100 == 0:
            self.save_metrics()

    def log_training_step(self, metrics: Dict[str, float]):
        """Log PPO training step metrics (loss, entropy, etc.)."""
        self.step += 1
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self.log_scalar(f"train/{key}", value, self.step)

    def log_llm_feedback(self, feedback: Dict[str, Any], episode: int):
        """Log LLM feedback event."""
        self.file_logger.info(f"LLM Feedback @ Episode {episode}: {json.dumps(feedback, default=str)}")
        if "score" in feedback:
            self.log_scalar("llm/feedback_score", feedback["score"], episode)
        if "confidence" in feedback:
            self.log_scalar("llm/confidence", feedback["confidence"], episode)

    def log_memory_state(self, memory_stats: Dict[str, Any], episode: int):
        """Log memory module state."""
        for key, value in memory_stats.items():
            if isinstance(value, (int, float)):
                self.log_scalar(f"memory/{key}", value, episode)

    def log_reward_weights(self, alpha: float, beta: float, episode: int):
        """Log dynamic reward weights."""
        self.log_scalar("reward/alpha", alpha, episode)
        self.log_scalar("reward/beta", beta, episode)

    def save_metrics(self):
        """Save all metrics history to JSON."""
        with open(self.log_dir / "metrics.json", "w") as f:
            json.dump(self.metrics_history, f, indent=2, default=str)

    def close(self):
        """Clean up resources."""
        self.save_metrics()
        if self.tb_writer:
            self.tb_writer.close()
        if self.wandb_run:
            self.wandb_run.finish()
