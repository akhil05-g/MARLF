"""Generate all paper figures from experiment results.

Usage:
    python paper/scripts/generate_plots.py
    python paper/scripts/generate_plots.py --results paper/results_final/all_results.json
"""

import sys
import json
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from paper.visualization.plots import (
    plot_training_curves,
    plot_ablation_comparison,
    plot_reward_weights,
    plot_memory_evolution,
    plot_cross_env_transfer,
)
from paper.visualization.tables import (
    generate_main_results_table,
    generate_ablation_table,
    generate_transfer_table,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=str, default="paper/results_final/all_results.json")
    parser.add_argument("--output", type=str, default="paper/results_final/figures")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    tables_dir = output.parent / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    with open(args.results, "r") as f:
        results = json.load(f)

    print("Generating publication figures...")

    # Training curves per environment
    for env_key in ["main_simple_spread_v3", "main_simple_tag_v3", "main_simple_reference_v3"]:
        if env_key in results:
            data = results[env_key]
            if "individual_results" in data:
                reward_data = {"MARLF": {"rewards": [r["rewards"] for r in data["individual_results"]]}}
                plot_training_curves(
                    reward_data,
                    str(output / f"training_{env_key}.png"),
                    title=f"Training: {env_key.replace('main_', '')}",
                )
                print(f"  [OK] {env_key} training curve")

    # Ablation comparison
    if "ablation" in results:
        plot_ablation_comparison(
            results["ablation"],
            str(output / "ablation_comparison.png"),
        )
        latex = generate_ablation_table(results["ablation"])
        with open(tables_dir / "ablation_table.tex", "w") as f:
            f.write(latex)
        print("  [OK] Ablation comparison + LaTeX table")

    # Main results table
    latex = generate_main_results_table(results)
    with open(tables_dir / "main_results_table.tex", "w") as f:
        f.write(latex)
    print("  [OK] Main results LaTeX table")

    # Transfer results
    if "transfer" in results:
        tr = results["transfer"]
        if "baseline_rewards" in tr and "transfer_rewards" in tr:
            plot_cross_env_transfer(
                tr["baseline_rewards"], tr["transfer_rewards"],
                tr.get("source_env", "spread"), tr.get("target_env", "tag"),
                str(output / "cross_env_transfer.png"),
            )
        latex = generate_transfer_table(tr)
        with open(tables_dir / "transfer_table.tex", "w") as f:
            f.write(latex)
        print("  [OK] Transfer results + LaTeX table")

    print(f"\nAll figures saved to: {output}")
    print(f"LaTeX tables saved to: {tables_dir}")


if __name__ == "__main__":
    main()
