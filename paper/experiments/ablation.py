"""Ablation study runner.

Systematically removes components to measure their contribution:
1. Full MARLF
2. Without memory module
3. Without LLM feedback
4. Without reward evolution (fixed weights)
5. Without noise filtering
6. Without cross-env transfer
"""

import logging
from copy import deepcopy
from typing import Any, Dict, List

from paper.experiments.runner import ExperimentRunner
from paper.experiments.metrics import MetricsComputer

logger = logging.getLogger(__name__)


ABLATION_CONFIGS = {
    "full_marlf": {
        "description": "Full MARLF system (all components)",
        "modifications": {},
    },
    "no_memory": {
        "description": "Without episodic memory module",
        "modifications": {
            "memory": {"capacity": 0, "confidence_threshold": 999},
            "reward": {"beta_init": 0.0, "beta_max": 0.0},
        },
    },
    "no_llm": {
        "description": "Without LLM feedback (pure MAPPO)",
        "modifications": {
            "llm": {"feedback_interval": 999999},
            "reward": {"alpha_init": 0.0, "alpha_max": 0.0, "warmup_episodes": 999999},
            "intrinsic_motivation": {"enabled": False},
        },
    },
    "no_reward_evolution": {
        "description": "Fixed reward weights (no dynamic evolution)",
        "modifications": {
            "reward": {"alpha_decay": 1.0, "beta_growth": 1.0, "evolution_interval": 999999},
        },
    },
    "no_noise_filter": {
        "description": "Without noise filtering on LLM feedback",
        "modifications": {
            "noise_filter": {"enabled": False},
        },
    },
    "no_intrinsic": {
        "description": "Without LLM-guided intrinsic motivation",
        "modifications": {
            "intrinsic_motivation": {"enabled": False},
        },
    },
    "no_coordination": {
        "description": "Without LLM coordination (no action biases)",
        "modifications": {
            "llm": {"coordination_interval": 999999},
        },
    },
}


class AblationRunner:
    """Runs systematic ablation studies."""

    def __init__(self, base_config: Dict[str, Any]):
        self.base_config = base_config
        self.results: Dict[str, Any] = {}

    def run_all(
        self,
        ablations: List[str] = None,
        seeds: List[int] = None,
    ) -> Dict[str, Any]:
        """Run all ablation experiments.

        Args:
            ablations: List of ablation names. None = all.
            seeds: Seeds for multi-seed runs.

        Returns:
            Complete ablation results.
        """
        if ablations is None:
            ablations = list(ABLATION_CONFIGS.keys())

        if seeds is None:
            seeds = self.base_config.get("experiment", {}).get("seeds", [42, 123, 456])

        runner = ExperimentRunner(self.base_config)

        for ablation_name in ablations:
            if ablation_name not in ABLATION_CONFIGS:
                logger.warning(f"Unknown ablation: {ablation_name}")
                continue

            abl = ABLATION_CONFIGS[ablation_name]
            logger.info(f"\n{'='*60}")
            logger.info(f"ABLATION: {ablation_name} — {abl['description']}")
            logger.info(f"{'='*60}")

            config = deepcopy(self.base_config)
            # Apply modifications
            for section, mods in abl["modifications"].items():
                if section not in config:
                    config[section] = {}
                config[section].update(mods)

            result = runner.run_multi_seed(
                config=config,
                name_prefix=f"ablation_{ablation_name}",
                seeds=seeds,
            )
            result["description"] = abl["description"]
            self.results[ablation_name] = result

        return self.results

    def generate_comparison_table(self) -> str:
        """Generate a LaTeX-ready comparison table from results."""
        if not self.results:
            return "No results to display."

        lines = [
            "\\begin{table}[h]",
            "\\centering",
            "\\caption{Ablation Study Results}",
            "\\begin{tabular}{lcccc}",
            "\\toprule",
            "Configuration & Final Reward & Convergence & Stability & Sample Eff. \\\\",
            "\\midrule",
        ]

        for name, result in self.results.items():
            fr = result.get("final_reward", {})
            cs = result.get("convergence_speed", {})
            st = result.get("stability", {})
            se = result.get("sample_efficiency", {})

            lines.append(
                f"{name.replace('_', ' ').title()} & "
                f"${fr.get('mean', 0):.2f} \\pm {fr.get('std', 0):.2f}$ & "
                f"${cs.get('mean', 0):.0f} \\pm {cs.get('std', 0):.0f}$ & "
                f"${st.get('mean', 0):.3f} \\pm {st.get('std', 0):.3f}$ & "
                f"${se.get('mean', 0):.3f} \\pm {se.get('std', 0):.3f}$ \\\\"
            )

        lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ])

        return "\n".join(lines)
