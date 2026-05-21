"""Side-by-side comparison: MARLF vs Pure MAPPO.

Runs both on the SAME seed with 100K steps and compares final rewards.
This PROVES whether MARLF helps or hurts.

Takes ~20 minutes.
"""
import sys
import os
import time
import logging
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(level=logging.WARNING, format="%(asctime)s | %(levelname)s | %(message)s")

from copy import deepcopy
from marlf.utils.config import load_config
from marlf.core.trainer import MAPPOTrainer

config = load_config()

# Common settings
TIMESTEPS = 100_000
SEED = 42
ENV = "simple_spread_v3"

config["training"]["total_timesteps"] = TIMESTEPS
config["project"]["seed"] = SEED
config["environment"]["name"] = ENV
config["experiment"] = {"auto_plot": False, "save_interval": 99999}
config["logging"] = {"tensorboard": False, "wandb": False, "console_interval": 5000, "verbose": 0}

print("=" * 70)
print("  MARLF vs MAPPO: Side-by-Side Proof Test")
print("=" * 70)
print(f"  Env: {ENV}  |  Steps: {TIMESTEPS:,}  |  Seed: {SEED}")
print()

# ═══════════════════════════════════════════════════════════
# RUN 1: Pure MAPPO (no LLM, no memory, no coordination)
# ═══════════════════════════════════════════════════════════
print("  [1/2] Training PURE MAPPO (baseline)...")
mappo_config = deepcopy(config)
mappo_config["project"]["log_dir"] = "results/comparison/mappo"
mappo_config["project"]["checkpoint_dir"] = "results/comparison/mappo/ckpt"
# Disable all MARLF features
mappo_config["llm"]["feedback_interval"] = 999999
mappo_config["llm"]["coordination_interval"] = 999999
mappo_config["reward"]["alpha_init"] = 0.0
mappo_config["reward"]["alpha_max"] = 0.0
mappo_config["reward"]["beta_init"] = 0.0
mappo_config["reward"]["beta_max"] = 0.0
mappo_config["reward"]["warmup_episodes"] = 999999
mappo_config["memory"] = {"capacity": 0}
mappo_config["noise_filter"] = {"enabled": False}
mappo_config["intrinsic_motivation"] = {"enabled": False}

t1 = time.time()
mappo_trainer = MAPPOTrainer(mappo_config, experiment_name="comparison_mappo")
mappo_results = mappo_trainer.train()
mappo_time = time.time() - t1
mappo_rewards = mappo_trainer._recent_rewards

print(f"       MAPPO done: {mappo_time:.0f}s, {len(mappo_rewards)} episodes, "
      f"best={mappo_results['best_reward']:.3f}")

# ═══════════════════════════════════════════════════════════
# RUN 2: MARLF (full system with all fixes)
# ═══════════════════════════════════════════════════════════
print("  [2/2] Training MARLF (full system)...")
marlf_config = deepcopy(config)
marlf_config["project"]["log_dir"] = "results/comparison/marlf"
marlf_config["project"]["checkpoint_dir"] = "results/comparison/marlf/ckpt"
# Use default MARLF settings (all fixes already in config)

t2 = time.time()
marlf_trainer = MAPPOTrainer(marlf_config, experiment_name="comparison_marlf")
marlf_results = marlf_trainer.train()
marlf_time = time.time() - t2
marlf_rewards = marlf_trainer._recent_rewards

print(f"       MARLF done: {marlf_time:.0f}s, {len(marlf_rewards)} episodes, "
      f"best={marlf_results['best_reward']:.3f}")

# ═══════════════════════════════════════════════════════════
# COMPARE RESULTS
# ═══════════════════════════════════════════════════════════
print()
print("=" * 70)
print("  COMPARISON RESULTS")
print("=" * 70)

def stats(rewards, window=100):
    if len(rewards) < window:
        window = len(rewards)
    early = np.mean(rewards[:window])
    late = np.mean(rewards[-window:])
    best = max(rewards)
    return early, late, best

mappo_early, mappo_late, mappo_best = stats(mappo_rewards)
marlf_early, marlf_late, marlf_best = stats(marlf_rewards)

print(f"  {'Metric':<25} {'MAPPO':>12} {'MARLF':>12} {'Winner':>10}")
print(f"  {'-'*25} {'-'*12} {'-'*12} {'-'*10}")
print(f"  {'Early reward (first 100)':<25} {mappo_early:>12.3f} {marlf_early:>12.3f} "
      f"{'MARLF' if marlf_early > mappo_early else 'MAPPO':>10}")
print(f"  {'Late reward (last 100)':<25} {mappo_late:>12.3f} {marlf_late:>12.3f} "
      f"{'MARLF' if marlf_late > mappo_late else 'MAPPO':>10}")
print(f"  {'Best reward':<25} {mappo_best:>12.3f} {marlf_best:>12.3f} "
      f"{'MARLF' if marlf_best > mappo_best else 'MAPPO':>10}")
print(f"  {'Total episodes':<25} {len(mappo_rewards):>12} {len(marlf_rewards):>12}")
print(f"  {'Wall time (s)':<25} {mappo_time:>12.0f} {marlf_time:>12.0f}")
print(f"  {'LLM calls':<25} {'0':>12} {marlf_results['llm_calls']:>12}")

improvement = ((marlf_late - mappo_late) / abs(mappo_late)) * 100 if mappo_late != 0 else 0

print()
if marlf_late > mappo_late:
    print(f"  >>> MARLF WINS by {improvement:+.1f}% on late reward <<<")
    print(f"  >>> SAFE to run full paper experiments <<<")
elif abs(marlf_late - mappo_late) / abs(mappo_late) < 0.05:
    print(f"  >>> ROUGHLY EQUAL ({improvement:+.1f}%) - need more steps to separate <<<")
    print(f"  >>> Run --quick (2hr) for definitive answer <<<")
else:
    print(f"  >>> MAPPO still ahead by {-improvement:.1f}% <<<")
    print(f"  >>> Further investigation needed <<<")

print("=" * 70)
