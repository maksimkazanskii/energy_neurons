
#!/usr/bin/env python3
"""
Plot fixed versus adaptive Gaussian-width continual-learning results.

Three independent figures:
    (a) Final retrieval accuracy versus dimension
    (b) Median path-based energy barrier versus dimension
    (c) Epsilon-50 noise robustness versus dimension

Styling matches plot_sigma_adaptive.py.

Fixed sigma:       #e6550d
Adaptive sigma(d): #2171b5

Only completed final-task runs are included.
Missing values are not imputed.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# Plot styling
# ============================================================

STYLES = {
    "Fixed $\\sigma$": {
        "color": "#e6550d",
        "marker": "o",
    },
    "Adaptive $\\sigma(d)$": {
        "color": "#2171b5",
        "marker": "o",
    },
}

LINE_ALPHA = 0.65
FILL_ALPHA = 0.15
LINE_WIDTH = 2.0
MARKER_SIZE = 4.0

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ============================================================
# Load experiment data
# ============================================================

def load_data(path, label, final_task, rho):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"{label}: missing results file {path}"
        )

    df = pd.read_csv(path)

    required = {
        "seed",
        "dimension",
        "rho",
        "task",
        "total_retrieval",
        "median_energy_barrier",
        "epsilon_50",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{path}: missing columns {sorted(missing)}"
        )

    for col in required:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    df = df[
        np.isclose(df["rho"], rho)
        & df["task"].eq(final_task)
        ].copy()

    df = df.drop_duplicates(
        ["seed", "dimension", "rho", "task"],
        keep="last",
    )

    df["configuration"] = label

    if df.empty:
        print(
            f"WARNING: No task={final_task}, "
            f"rho={rho} results for {label}"
        )

    return df


# ============================================================
# Aggregate across seeds
# ============================================================

def aggregate(df, metric):
    subset = df.copy()

    subset[metric] = pd.to_numeric(
        subset[metric],
        errors="coerce",
    )

    subset = subset[
        np.isfinite(subset[metric])
    ]

    if subset.empty:
        return pd.DataFrame(
            columns=["dimension", "mean", "sd", "n"]
        )

    result = (
        subset.groupby("dimension")[metric]
        .agg(
            mean="mean",
            sd="std",
            n="count",
        )
        .reset_index()
        .sort_values("dimension")
    )

    return result


# ============================================================
# Draw figure
# ============================================================

def draw_plot(
        ax,
        datasets,
        metric,
        ylabel,
        panel,
        scale=1.0,
        ylim=None,
):
    dimensions = set()
    has_curves = False

    for label, df in datasets.items():
        summary = aggregate(df, metric)

        if summary.empty:
            print(
                f"WARNING: No valid {metric} "
                f"values for {label}"
            )
            continue

        style = STYLES[label]

        x = summary["dimension"].to_numpy(
            dtype=float
        )

        y = (
                summary["mean"].to_numpy(dtype=float)
                * scale
        )

        sd = (
                summary["sd"].to_numpy(dtype=float)
                * scale
        )

        dimensions.update(x)
        has_curves = True

        # Mean curve
        ax.plot(
            x,
            y,
            "-o",
            color=style["color"],
            alpha=LINE_ALPHA,
            linewidth=LINE_WIDTH,
            markersize=MARKER_SIZE,
            label=label,
            zorder=3,
        )

        # Mean +/- standard deviation.
        # Single-seed SD is undefined and is not plotted.
        valid_sd = np.isfinite(sd)

        ax.fill_between(
            x,
            y - sd,
            y + sd,
            where=valid_sd,
            color=style["color"],
            alpha=FILL_ALPHA,
            linewidth=0,
            zorder=2,
            )

        for dim, n in zip(x, summary["n"]):
            if n < 5:
                print(
                    f"NOTE: {label}, d={int(dim)}, "
                    f"{metric}: {int(n)} valid seeds"
                )

    # Log2 representation dimension
    ax.set_xscale("log", base=2)

    if dimensions:
        dimensions = sorted(dimensions)
        ax.set_xticks(dimensions)
        ax.set_xticklabels(
            [str(int(d)) for d in dimensions]
        )

    ax.set_xlabel(
        "Representation dimension $d$"
    )

    ax.set_ylabel(ylabel)

    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        ax.set_ylim(bottom=0)

    # Panel letter above axes, not inside plot
    ax.set_title(
        f"({panel})",
        loc="left",
        fontweight="bold",
        fontsize=13,
        pad=8,
    )

    ax.grid(
        alpha=0.18,
        linewidth=0.7,
    )

    ax.set_axisbelow(True)

    ax.tick_params(
        labelsize=10,
        length=3,
    )

    if has_curves:
        ax.legend(
            frameon=False,
            loc="best",
            fontsize=9,
        )


# ============================================================
# Save one independent figure
# ============================================================

def save_figure(
        datasets,
        metric,
        ylabel,
        panel,
        filename,
        output_dir,
        scale=1.0,
        ylim=None,
):
    fig, ax = plt.subplots(
        figsize=(5.8, 4.2)
    )

    fig.subplots_adjust(
        left=0.16,
        right=0.97,
        bottom=0.16,
        top=0.88,
    )

    draw_plot(
        ax=ax,
        datasets=datasets,
        metric=metric,
        ylabel=ylabel,
        panel=panel,
        scale=scale,
        ylim=ylim,
    )

    for extension in (".pdf", ".png"):
        output_path = (
                output_dir / f"{filename}{extension}"
        )

        fig.savefig(
            output_path,
            bbox_inches="tight",
            **(
                {"dpi": 300}
                if extension == ".png"
                else {}
            ),
        )

        print(f"Saved: {output_path}")

    plt.close(fig)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--fixed",
        type=Path,
        default=Path(
            "results/article/"
            "fixed_sigma_continual/stages.csv"
        ),
    )

    parser.add_argument(
        "--adaptive",
        type=Path,
        default=Path(
            "results/article/"
            "adaptive_sigma_continual/stages.csv"
        ),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "results/article/sigma_comparison_plots"
        ),
    )

    parser.add_argument(
        "--task",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--rho",
        type=float,
        default=0.95,
    )

    args = parser.parse_args()

    datasets = {
        "Fixed $\\sigma$": load_data(
            args.fixed,
            "Fixed $\\sigma$",
            args.task,
            args.rho,
        ),
        "Adaptive $\\sigma(d)$": load_data(
            args.adaptive,
            "Adaptive $\\sigma(d)$",
            args.task,
            args.rho,
        ),
    }

    if all(df.empty for df in datasets.values()):
        raise ValueError(
            "No completed final-task results found."
        )

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    specifications = [
        (
            "a",
            "total_retrieval",
            "Final retrieval accuracy (%)",
            100.0,
            (0, 105),
            "figure_a_retrieval_vs_dimension",
        ),
        (
            "b",
            "median_energy_barrier",
            "Median path-based barrier (energy units)",
            1.0,
            None,
            "figure_b_barriers_vs_dimension",
        ),
        (
            "c",
            "epsilon_50",
            r"$\epsilon_{50}$ (multiples of pattern spacing)",
            1.0,
            None,
            "figure_c_epsilon50_vs_dimension",
        ),
    ]

    for (
            panel,
            metric,
            ylabel,
            scale,
            ylim,
            filename,
    ) in specifications:

        save_figure(
            datasets=datasets,
            metric=metric,
            ylabel=ylabel,
            panel=panel,
            filename=filename,
            output_dir=args.out,
            scale=scale,
            ylim=ylim,
        )

    print()
    print("Completed: 3 independent figures (PNG + PDF).")
    print(f"Output directory: {args.out.resolve()}")
    print(
        "Comparison: fixed width + original allocation "
        "versus adaptive width + noise-aware allocation."
    )


if __name__ == "__main__":
    main()
