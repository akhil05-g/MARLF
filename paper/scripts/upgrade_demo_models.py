"""Run Phase 6 (Auto-Upgrade Demo Models) standalone using existing results.

Usage:
    python paper/scripts/upgrade_demo_models.py
"""
import sys
import json
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch

output_dir = PROJECT_ROOT / "paper" / "results_final"
demo_ckpt_dir = PROJECT_ROOT / "results" / "checkpoints"
paper_ckpt_dir = output_dir / "checkpoints"

# Load results
with open(output_dir / "all_results.json") as f:
    all_results = json.load(f)

env_to_scenario = {
    "simple_spread_v3": "spread",
    "simple_tag_v3": "tag",
    "simple_reference_v3": "reference",
}

print("=" * 70)
print("  PHASE 6: Auto-Upgrade Demo Models (standalone)")
print("=" * 70)

upgraded = 0
for env_name, scenario in env_to_scenario.items():
    key = f"main_{env_name}"
    if key not in all_results:
        print(f"  {scenario:12s} | SKIP (no results for {key})")
        continue

    paper_best = all_results[key].get("final_reward", {}).get("mean", -999)

    # Check existing demo model
    demo_ckpt = demo_ckpt_dir / scenario / "latest.pt"
    existing_best = -999
    if demo_ckpt.exists():
        try:
            ckpt = torch.load(demo_ckpt, map_location="cpu", weights_only=False)
            existing_best = ckpt.get("best_reward",
                                     ckpt.get("metrics", {}).get("best_reward", -999))
        except Exception:
            pass

    print(f"  {scenario:12s} | paper={paper_best:.3f} vs demo={existing_best:.3f}", end="")

    if paper_best > existing_best:
        # Find best paper checkpoint for this env
        best_ckpt = None
        best_reward = -999

        glob_pattern = f"*{env_name}*/latest.pt"
        matching_files = list(paper_ckpt_dir.glob(glob_pattern))
        print(f"\n    Searching: {glob_pattern} -> {len(matching_files)} match(es)")

        for ckpt_file in matching_files:
            try:
                ckpt_data = torch.load(ckpt_file, map_location="cpu", weights_only=False)
                r = ckpt_data.get("best_reward",
                                  ckpt_data.get("metrics", {}).get("best_reward", -999))
                print(f"    {ckpt_file.parent.name}: best_reward={r:.3f}")
                if r > best_reward:
                    best_reward = r
                    best_ckpt = ckpt_file
            except Exception as e:
                print(f"    {ckpt_file.parent.name}: ERROR {e}")
                continue

        if best_ckpt:
            dest = demo_ckpt_dir / scenario
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_ckpt, dest / "latest.pt")
            print(f"    -> UPGRADED! (best_reward={best_reward:.3f} from {best_ckpt.parent.name})")
            upgraded += 1
        else:
            print(f"    -> no usable checkpoint found")
    else:
        print(f" -> demo is better, kept")

if upgraded > 0:
    print(f"\n  {upgraded} demo model(s) upgraded! Restart server to use new weights.")
else:
    print(f"\n  No upgrades performed.")
