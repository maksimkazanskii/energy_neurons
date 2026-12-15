
#!/usr/bin/env python3
"""
Analyze Hessian continual-learning experiment results.

Inputs:
    results/article/hessian_continual/per_run.csv
    results/article/hessian_continual/per_minimum.csv

Outputs:
    results/article/hessian_continual/analysis/
        hessian_table.tex
        hessian_table.csv
        hessian_exclusive_table.tex
        hessian_statistics.txt

No training is performed.

Usage:
    python src/article_experiments/continual_learning/analyze_hessian_results.py

    python src/article_experiments/continual_learning/analyze_hessian_results.py \
        --input results/article/hessian_continual \
        --expected-seeds 5
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = [
    ("n_detected_minima", "Detected minima"),
    ("n_exclusive_memories", "Exclusive memories"),
    ("lambda_min_mean", r"$\lambda_{\min}$"),
    ("lambda_max_mean", r"$\lambda_{\max}$"),
    ("condition_number_mean", r"$\kappa_H$"),
]

EXCLUSIVE_METRICS = [
    ("exclusive_lambda_min_mean", r"$\lambda_{\min}$"),
    ("exclusive_lambda_max_mean", r"$\lambda_{\max}$"),
    ("exclusive_condition_number_mean", r"$\kappa_H$"),
]

CONFIGS = ["Fixed", "Adaptive"]


def load_results(input_dir):
    run_path = input_dir / "per_run.csv"
    minimum_path = input_dir / "per_minimum.csv"

    if not run_path.exists():
        raise FileNotFoundError(run_path)

    runs = pd.read_csv(run_path)

    if minimum_path.exists():
        minima = pd.read_csv(minimum_path)
    else:
        minima = pd.DataFrame()
        print("WARNING: per_minimum.csv not found.")

    runs["configuration"] = (
        runs["configuration"].astype(str).str.capitalize()
    )

    if not minima.empty:
        minima["configuration"] = (
            minima["configuration"].astype(str).str.capitalize()
        )

    return runs, minima


def validate_runs(runs):
    required = {
        "configuration",
        "seed",
        "dimension",
        "n_detected_minima",
        "n_exclusive_memories",
    }

    required.update(metric for metric, _ in METRICS)
    required.update(metric for metric, _ in EXCLUSIVE_METRICS)

    missing = required - set(runs.columns)

    if missing:
        raise ValueError(
            f"Missing columns in per_run.csv: {sorted(missing)}"
        )

    keys = ["configuration", "seed", "dimension"]

    duplicates = runs.duplicated(keys, keep=False)

    if duplicates.any():
        raise ValueError(
            "Duplicate configuration/seed/dimension runs:\n"
            + runs.loc[duplicates, keys].to_string(index=False)
        )


def summarize(runs, metrics):
    """
    Each row of per_run.csv is one independent seed result.

    Aggregate over seeds, NOT over individual minima.
    """

    rows = []

    for (dimension, config), group in runs.groupby(
            ["dimension", "configuration"]
    ):
        row = {
            "dimension": int(dimension),
            "configuration": config,
            "n_seeds": len(group),
        }

        for metric, _ in metrics:
            values = pd.to_numeric(
                group[metric], errors="coerce"
            ).to_numpy(dtype=float)

            values = values[np.isfinite(values)]

            row[f"{metric}_mean"] = (
                float(np.mean(values))
                if len(values) else np.nan
            )

            row[f"{metric}_sd"] = (
                float(np.std(values, ddof=1))
                if len(values) > 1 else np.nan
            )

            row[f"{metric}_n"] = len(values)

        rows.append(row)

    return pd.DataFrame(rows)


def format_number(value, integer=False):
    if not np.isfinite(value):
        return "--"

    if integer:
        return f"{value:.1f}"

    absolute = abs(value)

    if absolute >= 100:
        return f"{value:.1f}"
    if absolute >= 10:
        return f"{value:.2f}"
    if absolute >= 1:
        return f"{value:.3f}"
    if absolute >= 0.01:
        return f"{value:.4f}"

    return f"{value:.3e}"


def format_stat(mean, sd, n, integer=False):
    if n == 0 or not np.isfinite(mean):
        return "--"

    mean_str = format_number(mean, integer=integer)

    if n < 2 or not np.isfinite(sd):
        return mean_str

    sd_str = format_number(sd, integer=integer)

    return rf"${mean_str}\pm{sd_str}$"


def get_stat(summary, dimension, config, metric):
    if summary.empty:
        return np.nan, np.nan, 0

    match = summary[
        (summary["dimension"] == dimension)
        & (summary["configuration"] == config)
        ]

    if match.empty:
        return np.nan, np.nan, 0

    row = match.iloc[0]

    return (
        row[f"{metric}_mean"],
        row[f"{metric}_sd"],
        int(row[f"{metric}_n"]),
    )


def build_latex_table(
        summary,
        metrics,
        caption,
        label,
        expected_seeds,
):
    n_metrics = len(metrics)
    n_columns = 1 + 2 * n_metrics

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{l{'cc' * n_metrics}}}",
        r"\toprule",
    ]

    header = [r"$d$"]

    for _, title in metrics:
        header.append(
            rf"\multicolumn{{2}}{{c}}{{{title}}}"
        )

    lines.append(" & ".join(header) + r" \\")

    start = 2

    for _ in metrics:
        lines.append(
            rf"\cmidrule(lr){{{start}-{start + 1}}}"
        )
        start += 2

    subheader = [""]

    for _ in metrics:
        subheader.extend(["Fixed", "Adaptive"])

    lines.append(" & ".join(subheader) + r" \\")
    lines.append(r"\midrule")

    dimensions = sorted(summary["dimension"].unique())

    for d in dimensions:
        cells = [str(int(d))]

        for metric, _ in metrics:
            for config in CONFIGS:
                mean, sd, n = get_stat(
                    summary, d, config, metric
                )

                integer = metric in {
                    "n_detected_minima",
                    "n_exclusive_memories",
                }

                cells.append(
                    format_stat(mean, sd, n, integer)
                )

        lines.append(" & ".join(cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])

    return "\n".join(lines) + "\n"


def export_summary_csv(summary, metrics, output_path):
    rows = []

    dimensions = sorted(summary["dimension"].unique())

    for d in dimensions:
        row = {"dimension": int(d)}

        for metric, _ in metrics:
            for config in CONFIGS:
                mean, sd, n = get_stat(
                    summary, d, config, metric
                )

                prefix = f"{metric}_{config.lower()}"

                row[prefix + "_mean"] = mean
                row[prefix + "_sd"] = sd
                row[prefix + "_n"] = n

        rows.append(row)

    pd.DataFrame(rows).to_csv(output_path, index=False)


def analyze_minima(minima, runs):
    """
    Diagnostic statistics only.

    Note that the original detection procedure already
    requires lambda_min > 1e-6, so positive definiteness
    is guaranteed among accepted minima.
    """

    lines = []

    if minima.empty:
        return ["No per-minimum data available."]

    lines.append("PER-MINIMUM DIAGNOSTICS")
    lines.append("=" * 60)

    keys = ["configuration", "seed", "dimension"]

    recorded = (
        minima.groupby(keys)
        .size()
        .rename("recorded_minima")
        .reset_index()
    )

    merged = runs.merge(recorded, on=keys, how="left")
    merged["recorded_minima"] = (
        merged["recorded_minima"].fillna(0)
    )

    mismatches = merged[
        merged["recorded_minima"]
        != merged["n_detected_minima"]
        ]

    if len(mismatches):
        lines.append(
            f"WARNING: {len(mismatches)} runs have "
            "inconsistent minimum counts."
        )

        for _, row in mismatches.iterrows():
            lines.append(
                f"  {row['configuration']} "
                f"d={int(row['dimension'])} "
                f"seed={int(row['seed'])}: "
                f"per_run={int(row['n_detected_minima'])}, "
                f"per_minimum={int(row['recorded_minima'])}"
            )
    else:
        lines.append(
            "Per-minimum counts match per-run counts."
        )

    if "positive_definite" in minima.columns:
        fraction = minima["positive_definite"].mean()

        lines.append(
            f"Accepted positive-definite fraction: "
            f"{fraction:.6f}"
        )
        lines.append(
            "This is enforced by minimum detection "
            "and is NOT an independent stability test."
        )

    if "grad_norm" in minima.columns:
        lines.append(
            "Maximum accepted gradient norm: "
            f"{minima['grad_norm'].max():.6g}"
        )

    lines.append("")

    for config in CONFIGS:
        subset = minima[
            minima["configuration"] == config
            ]

        if subset.empty:
            continue

        lines.append(f"{config}:")

        for d, group in subset.groupby("dimension"):
            exclusive = group[
                group["exclusive"] == 1
                ]

            lines.append(
                f"  d={int(d):3d}: "
                f"minima={len(group):5d}, "
                f"exclusive minima={len(exclusive):4d}, "
                f"median lambda_min="
                f"{group['lambda_min'].median():.5g}, "
                f"median condition="
                f"{group['condition_number'].median():.5g}"
            )

    return lines


def generate_report(
        runs,
        minima,
        summary,
        exclusive_summary,
        expected_seeds,
):
    lines = [
        "HESSIAN CONTINUAL-LEARNING ANALYSIS",
        "=" * 65,
        "",
        f"Total completed runs: {len(runs)}",
        f"Expected seeds per configuration/dimension: "
        f"{expected_seeds}",
        "",
        "COMPLETENESS",
        "-" * 65,
        ]

    dimensions = sorted(runs["dimension"].unique())

    for d in dimensions:
        for config in CONFIGS:
            group = runs[
                (runs["dimension"] == d)
                & (runs["configuration"] == config)
                ]

            seeds = sorted(group["seed"].astype(int).tolist())

            status = (
                "COMPLETE"
                if len(seeds) == expected_seeds
                else "INCOMPLETE"
            )

            lines.append(
                f"d={int(d):3d} {config:8s}: "
                f"n={len(seeds)}/{expected_seeds} "
                f"seeds={seeds} [{status}]"
            )

    lines.extend([
        "",
        "FIXED VS ADAPTIVE COMPARISON",
        "-" * 65,
        ])

    for d in dimensions:
        lines.append(f"\nd={int(d)}")

        for metric, label in METRICS:
            f_mean, _, f_n = get_stat(
                summary, d, "Fixed", metric
            )

            a_mean, _, a_n = get_stat(
                summary, d, "Adaptive", metric
            )

            if f_n == 0 or a_n == 0:
                lines.append(f"  {label}: incomplete")
                continue

            delta = a_mean - f_mean

            lines.append(
                f"  {label}: "
                f"Fixed={f_mean:.6g}, "
                f"Adaptive={a_mean:.6g}, "
                f"Delta(A-F)={delta:+.6g}"
            )

    lines.extend([
        "",
        "EXCLUSIVE ATTRACTOR HESSIAN COVERAGE",
        "-" * 65,
        ])

    for d in dimensions:
        for config in CONFIGS:
            _, _, n = get_stat(
                exclusive_summary,
                d,
                config,
                "exclusive_lambda_min_mean",
            )

            lines.append(
                f"d={int(d):3d} {config:8s}: "
                f"{n} seeds with exclusive attractors"
            )

    lines.extend([
        "",
        "INTERPRETATION NOTES",
        "-" * 65,
        "1. Each seed is weighted equally in the main tables.",
        "2. Hessian statistics are first averaged over minima "
        "within each run.",
        "3. Missing exclusive attractors produce NaN, not zero.",
        "4. Condition numbers are averaged per minimum; "
        "they are not ratios of averaged eigenvalues.",
        "5. Positive definiteness is imposed by the "
        "minimum-detection threshold.",
        "6. Detected minima are not necessarily retrievable "
        "memory attractors.",
        "7. These comparisons are descriptive, not "
        "statistical significance tests.",
        "",
        ])

    lines.extend(analyze_minima(minima, runs))

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(
        description="Analyze Hessian continual-learning CSVs."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "results/article/hessian_continual"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--expected-seeds",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    output = (
        args.output
        if args.output is not None
        else args.input / "analysis"
    )

    output.mkdir(parents=True, exist_ok=True)

    runs, minima = load_results(args.input)
    validate_runs(runs)

    summary = summarize(runs, METRICS)

    exclusive_summary = summarize(
        runs, EXCLUSIVE_METRICS
    )

    caption = (
        "Hessian spectrum and attractor stability after "
        "ten sequential tasks. Results are mean $\\pm$ "
        "standard deviation across random seeds. "
        "Each run contains 50 target memories. "
        "Hessian statistics are averaged over detected "
        "stable minima within each run before aggregation "
        "across seeds. Missing values indicate that no "
        "corresponding minima were detected."
    )

    latex = build_latex_table(
        summary,
        METRICS,
        caption,
        "tab:hessian_continual",
        args.expected_seeds,
    )

    (output / "hessian_table.tex").write_text(
        latex, encoding="utf-8"
    )

    export_summary_csv(
        summary,
        METRICS,
        output / "hessian_table.csv",
        )

    exclusive_caption = (
        "Local Hessian geometry of exclusive memory "
        "attractors after continual learning. "
        "Values are mean $\\pm$ standard deviation "
        "across seeds containing at least one exclusive "
        "attractor. A dash indicates no available "
        "exclusive-attractor measurements."
    )

    exclusive_latex = build_latex_table(
        exclusive_summary,
        EXCLUSIVE_METRICS,
        exclusive_caption,
        "tab:hessian_exclusive",
        args.expected_seeds,
    )

    (
            output / "hessian_exclusive_table.tex"
    ).write_text(
        exclusive_latex, encoding="utf-8"
    )

    report = generate_report(
        runs,
        minima,
        summary,
        exclusive_summary,
        args.expected_seeds,
    )

    (
            output / "hessian_statistics.txt"
    ).write_text(
        report, encoding="utf-8"
    )

    print("\nAnalysis complete.")
    print(f"Input:  {args.input.resolve()}")
    print(f"Output: {output.resolve()}")

    for name in [
        "hessian_table.tex",
        "hessian_table.csv",
        "hessian_exclusive_table.tex",
        "hessian_statistics.txt",
    ]:
        print(f"  {name}")

    print("\n" + report)


if __name__ == "__main__":
    main()
