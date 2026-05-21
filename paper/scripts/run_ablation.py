"""Run ablation studies — isolated from demo results.

Usage:
    python paper/scripts/run_ablation.py --quick           # 2 seeds, 50K steps
    python paper/scripts/run_ablation.py                   # Full 5 seeds
    python paper/scripts/run_ablation.py --ablations full_marlf no_memory no_llm
"""

import sys
import os
import logging
import argparse
import time
from pathlib import Path
from copy import deepcopy

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Force UTF-8 on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from marlf.utils.config import load_config
from paper.experiments.ablation import AblationRunner
from marlf.utils.io import save_results


def main():
    parser = argparse.ArgumentParser(description="MARLF Ablation Study")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--quick", action="store_true", help="Quick mode (50K steps, 2 seeds)")
    parser.add_argument("--ablations", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default="paper/results_final")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    config = load_config(args.config)

    # Redirect outputs to isolated folder
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "raw_data").mkdir(exist_ok=True)
    (output_dir / "tables").mkdir(exist_ok=True)

    config.setdefault("project", {})
    config["project"]["log_dir"] = str(output_dir / "logs")
    config["project"]["checkpoint_dir"] = str(output_dir / "checkpoints")
    config["project"]["figure_dir"] = str(output_dir / "figures")

    # Fix beta_max cap
    config.setdefault("reward", {})["beta_max"] = 0.4

    if args.quick:
        config["training"]["total_timesteps"] = 50_000
        if args.seeds is None:
            args.seeds = [42, 123]

    start = time.time()
    runner = AblationRunner(config)
    results = runner.run_all(ablations=args.ablations, seeds=args.seeds)

    save_results(str(output_dir / "raw_data" / "ablation_results.json"), results)

    elapsed = time.time() - start
    print(f"\n{'=' * 60}")
    print(f"  ABLATION COMPLETE — {elapsed/60:.1f} minutes")
    print(f"  Results: {output_dir / 'raw_data' / 'ablation_results.json'}")
    print(f"{'=' * 60}")
    print("\nLaTeX Table:")
    print(runner.generate_comparison_table())

    # Save LaTeX table
    with open(output_dir / "tables" / "ablation_table.tex", "w") as f:
        f.write(runner.generate_comparison_table())


if __name__ == "__main__":
    main()
