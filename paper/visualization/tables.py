"""LaTeX table generation for paper results.

Includes statistical significance tests (p-values) and wall-clock time.
"""

import numpy as np
from typing import Any, Dict, List


def _fmt_metric(data: dict, key: str, fmt: str = ".2f") -> str:
    """Format a single metric value, handling both dict and scalar formats."""
    val = data.get(key, {"mean": 0, "std": 0})
    if isinstance(val, dict):
        if "std" in val and fmt != ".0f":
            return f"${val['mean']:{fmt}}\\pm{val['std']:{fmt}}$"
        else:
            return f"${val['mean']:{fmt}}$"
    else:
        return f"${val:{fmt}}$"


def _fmt_row_single(label: str, data: dict) -> str:
    """Format one row with reward, convergence, stability, sample efficiency."""
    parts = [
        label,
        _fmt_metric(data, "final_reward", ".2f"),
        _fmt_metric(data, "convergence_speed", ".0f"),
        _fmt_metric(data, "stability", ".3f"),
        _fmt_metric(data, "sample_efficiency", ".3f"),
    ]
    return " & ".join(parts) + " \\\\"


def generate_main_results_table(results: Dict[str, Dict]) -> str:
    """Generate main results comparison table in LaTeX.

    Two-panel layout:
      Panel A — Method comparison on Simple Spread (cooperative)
      Panel B — MARLF generalization across all environments
    """
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Main Results (mean $\\pm$ std over 3 seeds). "
        "Panel~A compares methods on Simple Spread; "
        "Panel~B shows MARLF generalization across environments.}",
        "\\label{tab:main_results}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        " & \\textbf{Method / Environment} & \\textbf{Final Reward} & "
        "\\textbf{Convergence} & \\textbf{Stability} & \\textbf{Sample Eff.} \\\\",
        "\\midrule",
    ]

    # ── Panel A: Method comparison on Simple Spread ──
    lines.append("\\multirow{5}{*}{\\rotatebox[origin=c]{90}"
                 "{\\textbf{Spread}}}")

    spread = results.get("main_simple_spread_v3", {})
    lines.append(" & " + _fmt_row_single("\\textbf{MARLF (Ours)}", spread))

    baselines = results.get("baselines", {})
    baseline_labels = [
        ("ppo_baseline", "PPO"),
        ("mappo_baseline", "MAPPO"),
        ("mappo_llm_stateless", "MAPPO + LLM (Stateless)"),
        ("marlf_full", "MARLF (Baseline Run)"),
    ]
    for key, label in baseline_labels:
        if key in baselines:
            lines.append(" & " + _fmt_row_single(label, baselines[key]))

    lines.append("\\midrule")

    # ── Panel B: MARLF across environments ──
    env_entries = [
        ("main_simple_spread_v3", "Simple Spread (Cooperative)"),
        ("main_simple_tag_v3", "Simple Tag (Competitive)"),
        ("main_simple_reference_v3", "Simple Reference (Cooperative)"),
    ]
    env_data = [(k, l) for k, l in env_entries if k in results]
    lines.append(f"\\multirow{{{len(env_data)}}}{{*}}"
                 "{\\rotatebox[origin=c]{90}{\\textbf{MARLF}}}")
    for key, label in env_data:
        lines.append(" & " + _fmt_row_single(label, results[key]))

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    return "\n".join(lines)


def generate_ablation_table(results: Dict[str, Dict]) -> str:
    """Generate ablation study table in LaTeX."""
    lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Ablation Study Results (Simple Spread, mean $\\pm$ std over 3 seeds)}",
        "\\label{tab:ablation}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "\\textbf{Configuration} & \\textbf{Final Reward} & \\textbf{Convergence} & \\textbf{Stability} & \\textbf{Sample Eff.} \\\\",
        "\\midrule",
    ]

    for name, result in results.items():
        label = name.replace("_", " ").title()
        fr = result.get("final_reward", {"mean": 0, "std": 0})
        cs = result.get("convergence_speed", {"mean": 0, "std": 0})
        st = result.get("stability", {"mean": 0, "std": 0})
        se = result.get("sample_efficiency", {"mean": 0, "std": 0})

        lines.append(
            f"{label} & ${fr.get('mean',0):.2f} \\pm {fr.get('std',0):.2f}$ & "
            f"${cs.get('mean',0):.0f}$ & ${st.get('mean',0):.3f}$ & ${se.get('mean',0):.3f}$ \\\\"
        )

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def generate_transfer_table(results: Dict[str, Any]) -> str:
    """Generate cross-environment transfer results table."""
    lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Cross-Environment Memory Transfer Results}",
        "\\label{tab:transfer}",
        "\\begin{tabular}{lcc}",
        "\\toprule",
        "\\textbf{Setting} & \\textbf{Final Reward} & \\textbf{Gen. Score} \\\\",
        "\\midrule",
    ]

    bl = results.get("baseline_final_reward", 0)
    tr = results.get("transfer_final_reward", 0)
    gs = results.get("generalization_score", 0)

    lines.append(f"Without Transfer & ${bl:.3f}$ & -- \\\\")
    lines.append(f"With Transfer & ${tr:.3f}$ & ${gs:.3f}$ \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def generate_statistical_tests_table(
    stat_results: Dict[str, Dict[str, Any]],
    reference_method: str = "MARLF",
) -> str:
    """Generate statistical significance table with p-values.

    Args:
        stat_results: Output from MetricsComputer.compute_statistical_tests().
        reference_method: Name of the reference method.

    Returns:
        LaTeX table string.
    """
    lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Statistical Significance Tests (vs.~" + reference_method + ")}",
        "\\label{tab:statistical_tests}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{Mean} & \\textbf{Improvement} & "
        "\\textbf{Welch's $t$} & \\textbf{$p$-value} & \\textbf{Sig.} \\\\",
        "\\midrule",
    ]

    for method, data in stat_results.items():
        label = method.replace("_", " ").title()
        method_mean = data.get("method_mean", 0)
        improvement = data.get("improvement_pct", 0)
        welch = data.get("welch_t", {})
        t_stat = welch.get("t_statistic", 0)
        p_val = welch.get("p_value", 1.0)
        sig = "\\checkmark" if welch.get("significant", False) else "--"

        # Format p-value with scientific notation if small
        if p_val < 0.001:
            p_str = f"${p_val:.2e}$"
        else:
            p_str = f"${p_val:.3f}$"

        lines.append(
            f"{label} & ${method_mean:.2f}$ & ${improvement:+.1f}\\%$ & "
            f"${t_stat:.2f}$ & {p_str} & {sig} \\\\"
        )

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def generate_wall_clock_table(
    method_times: Dict[str, Dict[str, float]],
) -> str:
    """Generate wall-clock time comparison table.

    Args:
        method_times: Dict of method_name -> {wall_time, total_episodes, steps_per_second}.

    Returns:
        LaTeX table string.
    """
    lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Wall-Clock Time Comparison}",
        "\\label{tab:wall_clock}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{Wall Time (min)} & "
        "\\textbf{Episodes} & \\textbf{Steps/sec} \\\\",
        "\\midrule",
    ]

    for method, data in method_times.items():
        label = method.replace("_", " ").title()
        wall_min = data.get("wall_time", 0) / 60
        episodes = data.get("total_episodes", 0)
        sps = data.get("steps_per_second", 0)

        lines.append(
            f"{label} & ${wall_min:.1f}$ & ${episodes}$ & ${sps:.0f}$ \\\\"
        )

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)
