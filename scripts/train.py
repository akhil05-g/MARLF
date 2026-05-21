"""Main training script for MARLF.

Usage:
    python scripts/train.py
    python scripts/train.py --config config/experiments/spread.yaml
    python scripts/train.py --env simple_tag_v3 --timesteps 500000
    python scripts/train.py --name my_experiment --seed 123
    python scripts/train.py --resume results/checkpoints/marlf/latest.pt
    python scripts/train.py --auto-resume --name marlf_train
"""

import os
import sys
import logging
import argparse
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from marlf.core.trainer import MAPPOTrainer
from marlf.utils.config import load_config, validate_config


def parse_args():
    parser = argparse.ArgumentParser(description="MARLF Training")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--experiment-config", type=str, default=None, help="Experiment overlay config")
    parser.add_argument("--name", type=str, default="marlf_train", help="Experiment name")
    parser.add_argument("--env", type=str, default=None, help="Environment name override")
    parser.add_argument("--timesteps", type=int, default=None, help="Total timesteps override")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu/cuda)")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate override")
    parser.add_argument("--feedback-interval", type=int, default=None, help="LLM feedback interval")
    # New flags
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint path")
    parser.add_argument("--auto-resume", action="store_true", help="Auto-resume from latest checkpoint")
    parser.add_argument("--no-plot", action="store_true", help="Disable auto-plotting after training")
    parser.add_argument("--use-attention", action="store_true", help="Use attention-based network")
    parser.add_argument("--use-amp", action="store_true", help="Enable mixed precision training")
    return parser.parse_args()


def find_latest_checkpoint(experiment_name, ckpt_dir="results/checkpoints"):
    """Find latest checkpoint for auto-resume."""
    latest = Path(ckpt_dir) / experiment_name / "latest.pt"
    if latest.exists():
        return str(latest)
    return None


def main():
    args = parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    # Load config
    overrides = {}
    if args.env:
        overrides.setdefault("environment", {})["name"] = args.env
    if args.timesteps:
        overrides.setdefault("training", {})["total_timesteps"] = args.timesteps
    if args.seed:
        overrides.setdefault("project", {})["seed"] = args.seed
    if args.device:
        overrides.setdefault("project", {})["device"] = args.device
    if args.lr:
        overrides.setdefault("training", {})["lr"] = args.lr
    if args.feedback_interval:
        overrides.setdefault("llm", {})["feedback_interval"] = args.feedback_interval
    if args.use_attention:
        overrides.setdefault("network", {})["use_attention"] = True
    if args.use_amp:
        overrides.setdefault("training", {})["use_amp"] = True
    if args.no_plot:
        overrides.setdefault("experiment", {})["auto_plot"] = False

    config = load_config(
        config_path=args.config,
        experiment_config=args.experiment_config,
        overrides=overrides if overrides else None,
    )

    validate_config(config)

    # Determine resume path
    resume_path = args.resume
    if not resume_path and args.auto_resume:
        resume_path = find_latest_checkpoint(args.name)
        if resume_path:
            logging.info(f"Auto-resume: found {resume_path}")

    # Banner
    print("\n" + "=" * 60)
    print("  MARLF: Memory-Augmented RL with LLM Feedback")
    print("=" * 60)
    print(f"  Environment:  {config['environment']['name']}")
    print(f"  Timesteps:    {config['training']['total_timesteps']:,}")
    print(f"  LLM Model:    {config['llm'].get('model', 'N/A')}")
    print(f"  Device:       {config['project']['device']}")
    print(f"  Seed:         {config['project']['seed']}")
    if config.get("network", {}).get("use_attention"):
        print(f"  Network:      Attention (multi-head self-attention)")
    if config.get("training", {}).get("use_amp"):
        print(f"  AMP:          Enabled (mixed precision)")
    if resume_path:
        print(f"  Resuming:     {resume_path}")
    print("=" * 60 + "\n")

    # Create trainer
    trainer = MAPPOTrainer(config, experiment_name=args.name)

    # Resume if requested
    if resume_path:
        trainer.resume_from_checkpoint(resume_path)

    # Train
    results = trainer.train()

    # Summary
    print("\n" + "=" * 60)
    print("  Training Complete!")
    print("=" * 60)
    for key, value in results.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    print("=" * 60)

    # Hint for next steps
    print("\n  📊 Next steps:")
    print("     python scripts/auto_plot.py                          # Generate plots")
    print("     python scripts/visualize.py --checkpoint latest      # Replay agents")
    print("     python scripts/run_seeds.py --seeds 42 123 456       # Multi-seed run")


if __name__ == "__main__":
    main()
