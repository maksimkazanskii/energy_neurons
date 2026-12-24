#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# Plotting style
# ============================================================

COLORS = {
    "fixed": "#e6550d",
    "hebbian": "#2171b5",
}

METRICS = [
    "centers",
    "minima",
    "exclusive_targets",
    "stable_retrieval",
    "old_retrieval",
]

SEEDS = list(range(5))

SIGMAS = [
    0.20, 0.24, 0.28,
    0.32, 0.36, 0.40,
]

EPSILONS = [
    0.06, 0.10, 0.15,
    0.20, 0.30, 0.40,
    0.50, 0.60, 0.80,
    1.00, 1.25, 1.50,
]

LINE_ALPHA = 0.7
FILL_ALPHA = 0.3
LINE_WIDTH = 1.7
MARKER_SIZE = 2.0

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
# Load results
# ============================================================

def load_history(path):

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing results file: {path}"
        )

    df = pd.read_csv(path)

    required = [
        "seed",
        "model",
        "seen",
        *METRICS,
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"{path}: missing columns {sorted(missing)}"
        )

    for column in ["seed", "seen", *METRICS]:

        df[column] = pd.to_numeric(
            df[column],
            errors="raise",
        )

    for metric in [
        "stable_retrieval",
        "old_retrieval",
    ]:
        df[metric] *= 100

    return df


# ============================================================
# Validate completed experiments
# ============================================================

def validate(df, models, stages, source):

    keys = ["seed", "model", "seen"]

    if df.duplicated(keys).any():

        raise ValueError(
            f"Duplicate observations in {source}"
        )

    expected = {
        (seed, model, stage)
        for seed in SEEDS
        for model in models
        for stage in stages
    }

    actual = set(
        df[keys].itertuples(
            index=False,
            name=None,
        )
    )

    missing = expected - actual
    unexpected = actual - expected

    if missing:

        raise ValueError(
            f"Incomplete experiment: {source}\n"
            f"Missing observations: {sorted(missing)}"
        )

    if unexpected:

        raise ValueError(
            f"Unexpected observations in {source}:\n"
            f"{sorted(unexpected)}"
        )

    required_metrics = [
        "centers",
        "minima",
        "exclusive_targets",
        "stable_retrieval",
    ]

    if not np.isfinite(
            df[required_metrics].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            f"Non-finite results in {source}"
        )


# ============================================================
# Aggregate statistics
# ============================================================

def aggregate(df, group_columns):

    stats = (
        df.groupby(group_columns)[METRICS]
        .agg(["mean", "std", "count"])
    )

    stats.columns = [
        "_".join(column)
        for column in stats.columns
    ]

    return stats.reset_index()


# ============================================================
# Save figures
# ============================================================

def save_figure(fig, out, name):

    fig.tight_layout()

    # Save the original figure.
    for ext in ["pdf", "png"]:
        fig.savefig(
            out / f"{name}.{ext}",
            dpi=300,
            bbox_inches="tight",
        )

    # Save an additional version for the main manuscript.
    panels = {
        "sequential_retrieval": "a",
        "bandwidth_capacity": "b",
        "noise_retrieval": "c",
    }

    if name in panels:
        letter = panels[name]

        fig.axes[0].set_title(
            f"({letter})",
            loc="left",
            fontweight="bold",
            fontsize=13,
            pad=8,
        )

        fig.tight_layout()

        for ext in ["pdf", "png"]:
            fig.savefig(
                out / f"{name}_{letter}.{ext}",
                dpi=300,
                bbox_inches="tight",
            )

    plt.close(fig)


# ============================================================
# Accuracy plotting
# ============================================================

def plot_accuracy(
        stats,
        x,
        xlabel,
        out,
        name,
):

    metric = "stable_retrieval"

    fig, ax = plt.subplots(
        figsize=(5.4, 3.8)
    )

    for model in ["fixed", "hebbian"]:

        sub = stats[
            stats.model == model
            ].sort_values(x)

        if sub.empty:
            continue

        x_values = sub[x].to_numpy(
            dtype=float
        )

        mean = sub[
            f"{metric}_mean"
        ].to_numpy(dtype=float)

        sd = sub[
            f"{metric}_std"
        ].to_numpy(dtype=float)

        # Mean accuracy.
        ax.plot(
            x_values,
            mean,
            "-o",
            color=COLORS[model],
            alpha=LINE_ALPHA,
            linewidth=LINE_WIDTH,
            markersize=MARKER_SIZE,
            label=model.capitalize(),
            zorder=3,
        )

        # Shaded standard deviation band.
        ax.fill_between(
            x_values,
            mean - sd,
            mean + sd,
            where=np.isfinite(sd),
            color=COLORS[model],
            alpha=FILL_ALPHA,
            linewidth=0,
            zorder=2,
            )

    ax.set_xlabel(xlabel)

    ax.set_ylabel(
        "Stable retrieval accuracy (%)"
    )

    ticks = sorted(stats[x].unique())

    if x == "eps":
        ticks = [
            0.06, 0.20, 0.40, 0.60,
            0.80, 1.00, 1.25, 1.50,
        ]

    ax.set_xticks(ticks)

    if x in ["sigma", "eps"]:

        ax.set_xticklabels([
            f"{value:.2f}"
            for value in ticks
        ])

    ax.set_ylim(0, 105)

    ax.grid(
        axis="both",
        alpha=0.18,
        linewidth=0.7,
    )

    ax.set_axisbelow(True)

    ax.tick_params(
        labelsize=10,
        length=3,
    )

    ax.legend(
        frameon=False,
        loc="best",
        fontsize=9,
        markerscale=1.0,
    )

    save_figure(
        fig,
        out,
        name,
    )


# ============================================================
# Save numerical statistics
# ============================================================

def save_statistics(raw, stats, out, name):

    raw.to_csv(
        out / f"{name}_per_seed.csv",
        index=False,
        )

    stats.to_csv(
        out / f"{name}_stats.csv",
        index=False,
        )


# ============================================================
# Experiment 1: Sequential memory acquisition
# ============================================================

def sequential_experiment(root, out):

    path = root / "history.csv"

    raw = load_history(path)

    validate(
        raw,
        models=["fixed", "hebbian"],
        stages=list(range(5, 51, 5)),
        source=path,
    )

    stats = aggregate(
        raw,
        ["seen", "model"],
    )

    save_statistics(
        raw,
        stats,
        out,
        "sequential",
    )

    plot_accuracy(
        stats,
        x="seen",
        xlabel="Number of introduced memories",
        out=out,
        name="sequential_retrieval",
    )

    print("\n" + "=" * 70)
    print("Sequential memory acquisition")
    print("=" * 70)

    print(
        stats[[
            "seen",
            "model",
            "centers_mean",
            "minima_mean",
            "minima_std",
            "stable_retrieval_mean",
            "stable_retrieval_std",
        ]].to_string(index=False)
    )


# ============================================================
# Load parameter sweeps
# ============================================================

def load_sweep(
        root,
        parameter,
        values,
        models,
):

    rows = []

    for value in values:

        path = (
                root
                / f"{parameter}_{value:.2f}"
                / "history.csv"
        )

        df = load_history(path)

        validate(
            df,
            models=models,
            stages=list(range(5, 51, 5)),
            source=path,
        )

        # Only the final stage with 50 memories.
        df = df[
            df.seen == 50
            ].copy()

        df[parameter] = value

        rows.append(df)

    raw = pd.concat(
        rows,
        ignore_index=True,
    )

    stats = aggregate(
        raw,
        [parameter, "model"],
    )

    return raw, stats


# ============================================================
# LaTeX formatting
# ============================================================

def fmt(row, metric):

    mean = row[f"{metric}_mean"]
    sd = row[f"{metric}_std"]

    if pd.isna(mean):
        return "--"

    if pd.isna(sd):
        return f"{mean:.2f}"

    return f"{mean:.2f} $\\pm$ {sd:.2f}"


# ============================================================
# Table 1: Gaussian bandwidth
# ============================================================

def create_bandwidth_table(stats, out):

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Effect of Gaussian bandwidth on "
        r"the number of allocated components, detected "
        r"stable attractors, and exclusively represented "
        r"memories in CIFAR-100 representation space "
        r"($N=50$, $\epsilon=0.06$). Results are reported "
        r"as mean $\pm$ standard deviation across five seeds.}",
        r"\label{tab:natural_memory_bandwidth}",
        r"\begin{tabular}{cccc}",
        r"\toprule",
        r"$\sigma$ & Centers & Attractors & Exclusive \\",
        r"\midrule",
    ]

    for _, row in stats.sort_values(
            "sigma"
    ).iterrows():

        values = [
            f"{row.sigma:.2f}",
            fmt(row, "centers"),
            fmt(row, "minima"),
            fmt(row, "exclusive_targets"),
        ]

        lines.append(
            " & ".join(values) + r" \\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    (out / "bandwidth_table.tex").write_text(
        "\n".join(lines) + "\n"
    )


# ============================================================
# Table 2: Noise sensitivity
# ============================================================

def create_noise_table(stats, out):

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Effect of perturbation magnitude on "
        r"the number of allocated components, detected "
        r"stable attractors, and exclusively represented "
        r"memories in CIFAR-100 representation space "
        r"($N=50$, $\sigma=0.15$). Results are reported "
        r"as mean $\pm$ standard deviation across five seeds.}",
        r"\label{tab:natural_memory_noise}",
        r"\begin{tabular}{ccccccc}",
        r"\toprule",
        r"& \multicolumn{3}{c}{Fixed}"
        r" & \multicolumn{3}{c}{Hebbian} \\",
        r"\cmidrule(lr){2-4}"
        r"\cmidrule(lr){5-7}",
        r"$\epsilon$ & Centers & Attractors & Exclusive "
        r"& Centers & Attractors & Exclusive \\",
        r"\midrule",
    ]

    for eps in EPSILONS:

        sub = stats[
            np.isclose(stats.eps, eps)
        ]

        fixed = sub[
            sub.model == "fixed"
            ].iloc[0]

        hebbian = sub[
            sub.model == "hebbian"
            ].iloc[0]

        values = [
            f"{eps:.2f}",

            fmt(fixed, "centers"),
            fmt(fixed, "minima"),
            fmt(fixed, "exclusive_targets"),

            fmt(hebbian, "centers"),
            fmt(hebbian, "minima"),
            fmt(hebbian, "exclusive_targets"),
        ]

        lines.append(
            " & ".join(values) + r" \\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]

    (out / "noise_table.tex").write_text(
        "\n".join(lines) + "\n"
    )


# ============================================================
# Experiment 2: Gaussian bandwidth
# ============================================================


def plot_bandwidth_capacity(stats, out):

    sub = stats[stats.model == "hebbian"].sort_values("sigma")
    x = sub["sigma"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(5.4, 3.8))

    metrics = [
        ("centers", "Allocated components",
         COLORS["fixed"], "--", 2.0),
        ("minima", "Detected attractors",
         COLORS["hebbian"], "-", 2.0),
        ("stable_retrieval", "Stable retrieval",
         "#756bb1", "-.", 1.0),
    ]

    for metric, label, color, linestyle, scale in metrics:

        mean = sub[f"{metric}_mean"].to_numpy(dtype=float) * scale
        sd = sub[f"{metric}_std"].to_numpy(dtype=float) * scale

        ax.plot(
            x, mean,
            marker="o",
            linestyle=linestyle,
            color=color,
            alpha=LINE_ALPHA,
            linewidth=LINE_WIDTH,
            markersize=MARKER_SIZE,
            label=label,
            zorder=3,
        )

        ax.fill_between(
            x,
            np.clip(mean - sd, 0, 100),
            np.clip(mean + sd, 0, 100),
            color=color,
            alpha=FILL_ALPHA,
            linewidth=0,
            zorder=2,
        )

    ax.set_xlabel(r"Gaussian bandwidth $\sigma$")
    ax.set_ylabel("Percentage of introduced memories (%)")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:.2f}" for v in x])
    ax.set_ylim(0, 105)

    ax.grid(alpha=0.18, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=10, length=3)
    ax.legend(frameon=False, loc="best", fontsize=9)

    save_figure(fig, out, "bandwidth_capacity")


def bandwidth_experiment(root, out):

    raw, stats = load_sweep(
        root=root,
        parameter="sigma",
        values=SIGMAS,
        models=["hebbian"],
    )

    save_statistics(
        raw,
        stats,
        out,
        "bandwidth",
    )

    plot_accuracy(
        stats,
        x="sigma",
        xlabel=r"Gaussian bandwidth $\sigma$",
        out=out,
        name="bandwidth_retrieval",
    )

    plot_bandwidth_capacity(stats, out)

    create_bandwidth_table(
        stats,
        out,
    )

    print("\n" + "=" * 70)
    print("Gaussian bandwidth experiment")
    print("=" * 70)

    print(
        stats[[
            "sigma",
            "model",
            "centers_mean",
            "centers_std",
            "minima_mean",
            "minima_std",
            "exclusive_targets_mean",
            "exclusive_targets_std",
            "stable_retrieval_mean",
            "stable_retrieval_std",
            "old_retrieval_mean",
            "old_retrieval_std",
        ]].to_string(index=False)
    )


# ============================================================
# Experiment 3: Noise sensitivity
# ============================================================

def noise_experiment(root, out):

    raw, stats = load_sweep(
        root=root,
        parameter="eps",
        values=EPSILONS,
        models=["fixed", "hebbian"],
    )

    save_statistics(
        raw,
        stats,
        out,
        "noise",
    )

    plot_accuracy(
        stats,
        x="eps",
        xlabel=r"Perturbation magnitude $\epsilon$",
        out=out,
        name="noise_retrieval",
    )

    create_noise_table(
        stats,
        out,
    )

    print("\n" + "=" * 70)
    print("Noise sensitivity experiment")
    print("=" * 70)

    print(
        stats[[
            "eps",
            "model",
            "centers_mean",
            "centers_std",
            "minima_mean",
            "minima_std",
            "exclusive_targets_mean",
            "exclusive_targets_std",
            "stable_retrieval_mean",
            "stable_retrieval_std",
            "old_retrieval_mean",
            "old_retrieval_std",
        ]].to_string(index=False)
    )


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=Path(
            "results/article/cifar100_single_neuron"
        ),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    root = args.root

    out = (
        args.out
        if args.out is not None
        else root / "figures"
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Results directory: {root.resolve()}")
    print(f"Output directory:  {out.resolve()}")

    sequential_experiment(
        root / "memory",
        out,
        )

    bandwidth_experiment(
        root / "sigma",
        out,
        )

    noise_experiment(
        root / "eps",
        out,
        )

    print("\n" + "=" * 70)
    print("All three experiments processed successfully.")
    print(f"Outputs: {out.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()