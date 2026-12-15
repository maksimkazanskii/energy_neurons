
#!/usr/bin/env python3

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LINE_ALPHA = 0.65
FILL_ALPHA = 0.15
LINE_WIDTH = 2.0
MARKER_SIZE = 4.0

N_COLORS = {
    5: "#225ea8",
    10: "#74a9cf",
    20: "#d95f0e",
    40: "#fdae6b",
}

SIGMA_COLORS = {
    0.15: "#08519c",
    0.18: "#3182bd",
    0.22: "#6baed6",
    0.26: "#e6550d",
    0.30: "#fdae6b",
}

METRICS = [
    ("minima", "Number of detected minima", "(a)"),
    ("noisy_retrieval", "Noisy retrieval accuracy", "(b)"),
    ("epsilon_50", r"$\epsilon_{50}$", "(c)"),
]


def plot_series(ax, x, y, sd, color, label, fraction=False):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    sd = np.asarray(sd, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    ax.plot(
        x[valid],
        y[valid],
        "-o",
        color=color,
        alpha=LINE_ALPHA,
        linewidth=LINE_WIDTH,
        markersize=MARKER_SIZE,
        label=label,
        zorder=3,
    )

    lower = y - sd
    upper = y + sd

    if fraction:
        lower = np.clip(lower, 0, 1)
        upper = np.clip(upper, 0, 1)

    band_valid = valid & np.isfinite(sd)

    ax.fill_between(
        x,
        lower,
        upper,
        where=band_valid,
        color=color,
        alpha=FILL_ALPHA,
        linewidth=0,
        zorder=2,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Plot Gaussian-width sweep at fixed rho."
    )
    parser.add_argument("--csv", required=True)
    parser.add_argument("--rho", type=float, default=0.95)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    df = df[np.isclose(df["rho"], args.rho)].copy()

    if df.empty:
        raise ValueError(f"No data found for rho={args.rho}")

    ns = sorted(df["memories"].unique())
    sigmas = sorted(df["sigma"].unique())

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

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 4.2),
        constrained_layout=True,
    )

    for index, (metric, ylabel, panel) in enumerate(METRICS):
        ax = axes[index]

        mean_col = metric + "_mean"
        sd_col = metric + "_sd"

        for col in (mean_col, sd_col):
            if col not in df.columns:
                raise KeyError(f"Missing column: {col}")

        if index < 2:
            # Panels (a), (b): sigma on x-axis
            for n in ns:
                sub = (
                    df[df["memories"] == n]
                    .sort_values("sigma")
                )

                plot_series(
                    ax,
                    sub["sigma"],
                    sub[mean_col],
                    sub[sd_col],
                    N_COLORS.get(int(n), "#777777"),
                    f"G={n}",
                    fraction=(metric == "noisy_retrieval"),
                )

            ax.set_xlabel(r"Gaussian width $\sigma$")
            ax.set_xticks(sigmas)
            if metric == "noisy_retrieval":
                ax.set_ylim(-0.03, 1.05)
            else:
                ax.set_ylim(bottom=0)

        else:
            # Panel (c): N on x-axis
            for sigma in sigmas:
                sub = (
                    df[np.isclose(df["sigma"], sigma)]
                    .sort_values("memories")
                )

                color = SIGMA_COLORS.get(
                    round(float(sigma), 2),
                    "#777777",
                )

                plot_series(
                    ax,
                    sub["memories"],
                    sub[mean_col],
                    sub[sd_col],
                    color,
                    rf"$\sigma$={sigma:g}",
                )

            ax.set_xlabel("Number of target memories G")
            ax.set_xticks(ns)

        ax.set_ylabel(ylabel)
        ax.set_title(
            panel,
            loc="left",
            fontweight="bold",
            fontsize=13,
            pad=8,
        )
        ax.grid(alpha=0.18, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, ncol=2, loc="best")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")

    plt.close(fig)

    print(f"Saved: {out.with_suffix('.pdf')}")
    print(f"Saved: {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
