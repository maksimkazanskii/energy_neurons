#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--fixed-root", type=Path, required=False,
                    help="Matching final-checkpoint Fixed EN reference runs")
parser.add_argument("--class-only", action="store_true")
args = parser.parse_args()

if not args.class_only and args.fixed_root is None:
    parser.error("--fixed-root is required unless --class-only is used")

args.out.mkdir(parents=True, exist_ok=True)

# Match Two Spirals plotting style.
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 9,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.10,
    "grid.linewidth": 0.7,
})

BLUE = "#4682B4"
ORANGE = "#E68632"


def save(fig, name):
    for ext in ("pdf", "png"):
        path = args.out / f"{name}.{ext}"
        fig.savefig(path, dpi=300)
        print(f"Saved: {path}")

    panels = {'fashion_class_count': 'c'}

    if name in panels:
        letter = panels[name]

        fig.axes[0].set_title(
            f"({letter})",
            loc="left",
            fontsize=13,
            fontweight="bold",
            pad=8,
        )

        fig.tight_layout(rect=(0, 0.15, 1, 1))

        for ext in ("pdf", "png"):
            path = args.out / f"{name}_{letter}.{ext}"
            fig.savefig(path, dpi=300)
            print(f"Saved: {path}")

    plt.close(fig)


def draw_curve(ax, x, mean, sd, color, label,
               marker="o", linestyle="-"):

    x = np.asarray(x, dtype=float)
    mean = np.asarray(mean, dtype=float)
    sd = np.asarray(sd, dtype=float)

    ax.fill_between(
        x, mean - sd, mean + sd,
        color=color,
        alpha=0.15,
        linewidth=0,
           )

    ax.plot(
        x, mean,
        color=color,
        alpha=1,
        linewidth=1.4,
        marker=marker,
        markersize=3,
        linestyle=linestyle,
        label=label,
    )


def style(ax, panel):
    ax.grid(True, alpha=0.10, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.minorticks_off()

    ax.set_title(
        f"({panel})",
        loc="left",
        fontsize=12,
        fontweight="bold",
        pad=5,
    )


# --------------------------------------------------
# (b) Class-count ablation
# --------------------------------------------------

df = pd.read_csv(args.root / "class_count_summary.csv")

df["x"] = df["setting"].astype(str).str.extract(
    r"(\d+(?:\.\d+)?)"
)[0].astype(float)

df = df.sort_values("x")

fig, ax = plt.subplots(figsize=(5.4, 3.8))

draw_curve(
    ax,
    df["x"],
    df["minima_mean"],
    df["minima_sd"],
    BLUE,
    "Hebbian EN",
    marker="s", linestyle="--",
)

ax.set_xlabel("Number of classes")
ax.set_ylabel("Number of detected minima")
ax.set_xticks(df["x"])
ax.set_ylim(bottom=0)

ax.grid(True, alpha=0.10, linewidth=0.7)
ax.set_axisbelow(True)

fig.tight_layout(rect=(0, 0.15, 1, 1))
save(fig, "fashion_class_count")

if args.class_only:
    raise SystemExit(0)


# --------------------------------------------------
# (c) Data-availability ablation
# --------------------------------------------------

df = pd.read_csv(args.root / "data_fraction_summary.csv")

df["x"] = df["setting"].astype(str).str.extract(
    r"(\d+(?:\.\d+)?)"
)[0].astype(float)

if df["x"].max() <= 1:
    df["x"] *= 100

df = df.sort_values("x")

# Fixed EN has no Hebbian adaptation: repeat one reference, not new runs.
fixed = {}
for path in sorted(args.fixed_root.rglob("fixed/metrics.json")):
    m = json.loads(path.read_text())
    seed = int(m["seed"])
    if seed in fixed:
        raise ValueError(f"Duplicate Fixed EN seed {seed}: {path}")
    fixed[seed] = float(m["detected_minima"])
if set(fixed) != set(range(5)):
    raise ValueError(f"Expected Fixed EN seeds 0–4; found {sorted(fixed)}")
if not np.isfinite(list(fixed.values())).all():
    raise ValueError("Nonfinite Fixed EN minima")
if not (df["n"] == 5).all():
    raise ValueError("Expected five Hebbian seeds per fraction")
mean = np.mean(list(fixed.values()))
sd = np.std(list(fixed.values()), ddof=1)
print(f"Fixed EN reference: {mean:.2f} ± {sd:.2f} (5 seeds)")
print("Verify reference configuration and checkpoint protocol before publication.")

fig, ax = plt.subplots(figsize=(5.4, 3.8))
x = df["x"].to_numpy(dtype=float)
draw_curve(ax, x, np.full(len(x), mean), np.full(len(x), sd),
           ORANGE, "Fixed EN (reference)", marker="o", linestyle="-")
draw_curve(ax, x, df["minima_mean"], df["minima_sd"],
           BLUE, "Hebbian EN", marker="s", linestyle="--")
ax.set_xlabel("Data available for adaptation (%)")
ax.set_ylabel("Number of detected minima")
ax.set_xticks(x)
ax.set_ylim(0, max(280, 1.05 * (mean + sd),
                   1.05 * (df["minima_mean"] + df["minima_sd"]).max()))
style(ax, "c")
fig.legend(loc="lower center", ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0.15, 1, 1))
save(fig, "fashion_data_fraction")
