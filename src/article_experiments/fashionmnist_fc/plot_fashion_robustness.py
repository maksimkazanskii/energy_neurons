#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


parser = argparse.ArgumentParser()

parser.add_argument(
    "--input",
    required=True,
    type=Path
)

parser.add_argument(
    "--out",
    type=Path,
    default=Path("figures")
)

args = parser.parse_args()

args.out.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# Load per-seed results
# ---------------------------------------------------------

data = pd.read_csv(args.input)

required = {
    "seed",
    "model",
    "n_classes",
    "attractors"
}

if not required.issubset(data.columns):
    raise ValueError(
        f"Missing columns: {required - set(data.columns)}"
    )

data["model"] = data["model"].str.lower()

data = data[
    data["model"].isin(["fixed", "hebbian"])
].copy()

if data.empty:
    raise ValueError("No Fixed or Hebbian results found.")

keys = ["seed", "model", "n_classes"]

if data.duplicated(keys).any():
    raise ValueError("Duplicate per-seed observations.")


# ---------------------------------------------------------
# Aggregate across seeds
# ---------------------------------------------------------

stats = (
    data.groupby(["model", "n_classes"])["attractors"]
    .agg(mean="mean", std="std", n="count")
    .reset_index()
)

print(stats.to_string(index=False))

if (stats["n"] != 5).any():
    print("WARNING: Some configurations lack five seeds.")

stats.to_csv(
    args.out / "attractors_classes_stats.csv",
    index=False
)


# ---------------------------------------------------------
# Plot settings
# ---------------------------------------------------------

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

colors = {
    "fixed": "#E6550D",
    "hebbian": "#2171B5",
}

labels = {
    "fixed": "Fixed",
    "hebbian": "Hebbian",
}


# ---------------------------------------------------------
# Plot attractor counts
# ---------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(5.4, 3.8),
    layout="constrained"
)

for model in ["fixed", "hebbian"]:

    subset = stats[
        stats["model"] == model
        ].sort_values("n_classes")

    if subset.empty:
        continue

    x = subset["n_classes"].to_numpy(dtype=float)
    mean = subset["mean"].to_numpy(dtype=float)
    std = subset["std"].to_numpy(dtype=float)

    color = colors[model]

    # Mean ± sample standard deviation.

    ax.fill_between(
        x,
        mean - std,
        mean + std,
        color=color,
        alpha=0.20,
        linewidth=0,
        zorder=1
    )

    # Mean attractor count.

    ax.plot(
        x,
        mean,
        color=color,
        alpha=0.85,
        linestyle="-",
        marker="o",
        markerfacecolor=color,
        markeredgecolor=color,
        markersize=3.5,
        linewidth=1.7,
        label=labels[model],
        zorder=3
    )


# ---------------------------------------------------------
# Axes
# ---------------------------------------------------------

ax.set_xlabel("Number of classes")
ax.set_ylabel("Number of stable attractors")

ax.set_xticks(
    sorted(data["n_classes"].unique())
)

ax.set_ylim(bottom=0)

ax.grid(
    True,
    alpha=0.12,
    linewidth=0.7
)

ax.set_axisbelow(True)

ax.legend(
    frameon=False,
    loc="best"
)


# ---------------------------------------------------------
# Save figures
# ---------------------------------------------------------

for ext in ["pdf", "png", "svg"]:

    path = args.out / f"attractors_classes.{ext}"

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Saved: {path}")

plt.close(fig)

print("Done.")