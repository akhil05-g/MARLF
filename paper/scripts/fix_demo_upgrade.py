"""Fix the demo model upgrade — the spread checkpoint was wrong.

The glob *simple_spread_v3* incorrectly matched
transfer_with_simple_spread_v3_to_simple_tag_v3 (a Tag environment run).
This script re-does the upgrade with correct matching.
"""
import sys
import json
import shutil
import torch
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).parent.parent.parent
output_dir = PROJECT_ROOT / "paper" / "results_final"
demo_ckpt_dir = PROJECT_ROOT / "results" / "checkpoints"
paper_ckpt_dir = output_dir / "checkpoints"

# Correct mapping: only match checkpoints that TRAINED on this environment
# (not transfer checkpoints that merely mention it in the name)
env_to_correct_prefix = {
    "spread": "main_simple_spread_v3_seed",
    "tag": "main_simple_tag_v3_seed",
    "reference": "main_simple_reference_v3_seed",
}

print("=" * 70)
print("  FIXING DEMO MODEL UPGRADES (correct checkpoint matching)")
print("=" * 70)

for scenario, prefix in env_to_correct_prefix.items():
    best_ckpt = None
    best_reward = -999
    
    # Only match main training checkpoints for this specific environment
    for ckpt_dir in sorted(paper_ckpt_dir.glob(f"{prefix}*")):
        ckpt_file = ckpt_dir / "latest.pt"
        if not ckpt_file.exists():
            continue
        try:
            data = torch.load(ckpt_file, map_location="cpu", weights_only=False)
            r = data.get("best_reward", data.get("metrics", {}).get("best_reward", -999))
            print(f"  {ckpt_dir.name}: best_reward={r:.3f}")
            if r > best_reward:
                best_reward = r
                best_ckpt = ckpt_file
        except Exception as e:
            print(f"  {ckpt_dir.name}: ERROR {e}")
    
    if best_ckpt:
        dest = demo_ckpt_dir / scenario
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_ckpt, dest / "latest.pt")
        print(f"  → {scenario}: DEPLOYED {best_ckpt.parent.name} (best_reward={best_reward:.3f})")
    else:
        print(f"  → {scenario}: no checkpoint found")
    print()
