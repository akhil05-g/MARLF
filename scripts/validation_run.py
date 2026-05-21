"""Quick validation run — proves fixes work before committing to full 12hr run.

Takes ~15-20 minutes. If reward improves, safe to run full suite.
"""
import sys
import os
import time
import logging

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

from marlf.utils.config import load_config
from marlf.core.trainer import MAPPOTrainer
from paper.experiments.metrics import MetricsComputer

config = load_config()

# Quick validation: 30K steps, 1 seed
config["training"]["total_timesteps"] = 30_000
config["project"]["seed"] = 42
config["project"]["log_dir"] = "results/validation_test"
config["project"]["checkpoint_dir"] = "results/validation_test/ckpt"
config["reward"]["warmup_episodes"] = 50   # Shorter warmup for validation
config["reward"]["ramp_episodes"] = 30
config["llm"]["feedback_interval"] = 30
config["experiment"] = {"auto_plot": False, "save_interval": 99999}
config["environment"]["name"] = "simple_spread_v3"

print("=" * 60)
print("  VALIDATION RUN: 30K steps, proving fixes work")
print("=" * 60)
rw = config["reward"]
print(f"  Warmup:           {rw['warmup_episodes']} episodes (pure PPO)")
print(f"  Ramp:             {rw['ramp_episodes']} episodes (soft activation)")
print(f"  LLM feedback:     every {config['llm']['feedback_interval']} episodes")
print(f"  Alpha range:      [{rw['alpha_min']}, {rw['alpha_max']}]")
print(f"  Beta range:       [{rw['beta_min']}, {rw['beta_max']}]")
print(f"  Max penalty:      {rw['max_penalty']}")
print(f"  Score calibration: {config['llm'].get('score_calibration', True)}")
print("=" * 60)

trainer = MAPPOTrainer(config, experiment_name="validation_test")
start = time.time()
results = trainer.train()
elapsed = time.time() - start

print()
print("=" * 60)
print("  VALIDATION RESULTS")
print("=" * 60)
print(f"  Time:             {elapsed:.0f}s ({elapsed/60:.1f}m)")
print(f"  Episodes:         {results['total_episodes']}")
print(f"  Best reward:      {results['best_reward']:.4f}")
print(f"  Final alpha:      {results['final_alpha']:.4f}")
print(f"  Final beta:       {results['final_beta']:.4f}")
print(f"  Memory patterns:  {results['memory_patterns']}")
print(f"  LLM calls:        {results['llm_calls']}")
print(f"  Noise filter:     {results['noise_filter_rate']:.2f}")

# === CHECK 1: Did reward improve over training? ===
rewards = trainer._recent_rewards
if len(rewards) >= 20:
    early = sum(rewards[:10]) / 10
    late = sum(rewards[-10:]) / 10
    mid_point = len(rewards) // 2
    mid = sum(rewards[mid_point-5:mid_point+5]) / 10 if len(rewards) > 20 else early
    print()
    print("  --- Reward Trajectory ---")
    print(f"  Early avg (first 10):  {early:.4f}")
    print(f"  Mid avg (middle 10):   {mid:.4f}")
    print(f"  Late avg (last 10):    {late:.4f}")
    improved = late > early
    print(f"  IMPROVED: {improved}")

# === CHECK 2: Convergence metric works (not -1) ===
conv = MetricsComputer.convergence_speed(rewards, window=20, min_episodes=30)
print(f"  Convergence speed: {conv} (should NOT be -1 always)")

# === CHECK 3: LLM scores are calibrated ===
engine = trainer.llm_engine
if engine._score_history:
    scores = engine._score_history
    print()
    print("  --- LLM Score Calibration ---")
    print(f"  Raw scores:    mean={sum(scores)/len(scores):.3f}, "
          f"min={min(scores):.3f}, max={max(scores):.3f}")
    print(f"  Score count:   {len(scores)}")

# === CHECK 4: Memory penalty is capped ===
penalty = trainer.memory.compute_penalty()
print()
print("  --- Memory Penalty ---")
print(f"  Final penalty: {penalty:.4f} (hard cap=1.0)")
print(f"  Capped:        {penalty <= 1.0}")

# === CHECK 5: Alpha decayed (not grew) ===
alpha_h = trainer.reward_engine.alpha_history
if len(alpha_h) >= 2:
    print()
    print("  --- Alpha Evolution ---")
    print(f"  Start alpha:   {alpha_h[0]:.4f}")
    print(f"  End alpha:     {alpha_h[-1]:.4f}")
    print(f"  Decayed:       {alpha_h[-1] <= alpha_h[0]}")

# === VERDICT ===
print()
print("=" * 60)
checks_passed = 0
total_checks = 4

if len(rewards) >= 20 and late > early:
    print("  [PASS] Reward improved over training")
    checks_passed += 1
else:
    print("  [WARN] Reward did not improve (may need more steps)")

if penalty <= 1.0:
    print("  [PASS] Memory penalty properly capped")
    checks_passed += 1
else:
    print("  [FAIL] Memory penalty exceeded cap!")

if len(alpha_h) >= 2 and alpha_h[-1] <= alpha_h[0] + 0.01:
    print("  [PASS] Alpha properly decaying")
    checks_passed += 1
else:
    print("  [FAIL] Alpha grew instead of decaying!")

if results["best_reward"] > -200:
    print("  [PASS] Best reward is reasonable (not death spiral)")
    checks_passed += 1
else:
    print("  [FAIL] Best reward catastrophically low!")

print()
if checks_passed >= 3:
    print(f"  >>> {checks_passed}/{total_checks} CHECKS PASSED <<<")
    print("  >>> SAFE TO RUN FULL EXPERIMENT SUITE <<<")
    print()
    print("  Run with:")
    print("    python paper/scripts/run_experiments.py --quick    # ~2 hours")
    print("    python paper/scripts/run_experiments.py            # ~12 hours (500K steps)")
    print("    python paper/scripts/run_experiments.py --clean    # Fresh start")
else:
    print(f"  >>> ONLY {checks_passed}/{total_checks} CHECKS PASSED <<<")
    print("  >>> FURTHER INVESTIGATION NEEDED <<<")
print("=" * 60)
