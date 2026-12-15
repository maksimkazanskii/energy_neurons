#!/usr/bin/env python3
"""Adaptive Gaussian memory sweep: two publication panels + horizontal merged figure.

Reads --input/N10/summary.csv, N20/summary.csv, etc.
Uses already aggregated *_mean and *_sd (does NOT average them as raw seeds).
Style follows plot_multidimensional(5).py.
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LINE_ALPHA, FILL_ALPHA, LINE_WIDTH, MARKER_SIZE = .65, .15, 2., 4.
DIMENSION_COLORS = {
    1: "#08306b", 2: "#08519c", 4: "#2171b5", 8: "#6baed6",
    16: "#bdd7e7", 32: "#fdd0a2", 64: "#fdae6b",
    128: "#e6550d", 256: "#a63603", 512: "#6a51a3"
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.labelsize": 11, "axes.titlesize": 11,
    "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False
})
METRICS = ("attractor_count", "retrieval_accuracy")


def load_data(root, counts, rho):
    frames = []
    for n in counts:
        folder = root / f"N{n}"
        summary_path = folder / "summary.csv"
        raw_path = folder / "all_results.csv"
        if summary_path.is_file():
            df = pd.read_csv(summary_path)
            if "memories" not in df.columns:
                df["memories"] = n
            df["memories"] = pd.to_numeric(df["memories"], errors="coerce")
            df = df[df["memories"] == n].copy()
            if "rho" in df:
                df = df[np.isclose(pd.to_numeric(df["rho"], errors="coerce"), rho)].copy()
            if df.empty:
                raise ValueError(f"No N={n}, rho={rho} rows in {summary_path}")
            # Experiment script already calculates mean and sample SD over seeds.
            missing = [f"{m}_mean" for m in METRICS if f"{m}_mean" not in df]
            if missing:
                raise ValueError(f"Missing {missing} in {summary_path}. "
                                 f"Available columns: {list(df.columns)}")
            for m in METRICS:
                if f"{m}_sd" not in df:
                    df[f"{m}_sd"] = np.nan
            print(f"Loaded: {summary_path} ({len(df)} dimensions)")
        elif raw_path.is_file():
            raw = pd.read_csv(raw_path)
            if "memories" in raw:
                raw = raw[pd.to_numeric(raw["memories"], errors="coerce") == n]
            if "rho" in raw:
                raw = raw[np.isclose(pd.to_numeric(raw["rho"], errors="coerce"), rho)]
            required = {"dimension", *METRICS}
            if not required.issubset(raw.columns):
                raise ValueError(f"{raw_path} lacks {sorted(required-set(raw.columns))}")
            df = raw.groupby("dimension", as_index=False).agg(
                attractor_count_mean=("attractor_count", "mean"),
                attractor_count_sd=("attractor_count", "std"),
                retrieval_accuracy_mean=("retrieval_accuracy", "mean"),
                retrieval_accuracy_sd=("retrieval_accuracy", "std"),
            )
            df["memories"] = n
            print(f"Loaded raw results: {raw_path}")
        else:
            raise FileNotFoundError(
                f"Neither {summary_path} nor {raw_path} exists.\n"
                f"Complete the experiment for N={n} first.")
        df["dimension"] = pd.to_numeric(df["dimension"], errors="coerce")
        frames.append(df[["dimension", "memories"] +
                         [f"{m}_{s}" for m in METRICS for s in ("mean", "sd")]])
    data = pd.concat(frames, ignore_index=True)
    if data.duplicated(["dimension", "memories"]).any():
        raise ValueError("Duplicate dimension/memory rows; check input files and rho.")
    data = data.sort_values(["dimension", "memories"])
    print(f"Ready: {len(data)} dimension × memory combinations")
    return data


def draw(ax, df, metric, ylabel, title, panel, counts, fraction=False, legend=True):
    dims = sorted(df["dimension"].dropna().unique())
    fallback = plt.cm.coolwarm(np.linspace(0, 1, len(dims)))
    for idx, d in enumerate(dims):
        sub = df[df["dimension"] == d].sort_values("memories")
        x = sub["memories"].to_numpy(dtype=float)
        y = pd.to_numeric(sub[f"{metric}_mean"], errors="coerce").to_numpy(dtype=float)
        sd = pd.to_numeric(sub[f"{metric}_sd"], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        color = DIMENSION_COLORS.get(int(d), fallback[idx])
        ax.plot(x[valid], y[valid], "-o", color=color, alpha=LINE_ALPHA,
                linewidth=LINE_WIDTH, markersize=MARKER_SIZE,
                label=f"d={int(d)}", zorder=3)
        lower, upper = y - sd, y + sd
        if fraction:
            lower, upper = np.clip(lower, 0, 1), np.clip(upper, 0, 1)
        ax.fill_between(x, lower, upper, where=valid & np.isfinite(sd),
                        color=color, alpha=FILL_ALPHA, linewidth=0, zorder=2)
    ax.set_xlabel("Number of target memories $N$")
    ax.set_xticks(counts)
    ax.set_ylabel(ylabel)
    #ax.set_title(title, pad=8, fontsize=11)
    ax.set_title(f"({panel})", loc="left", fontweight="bold", fontsize=13, pad=8)
    if fraction:
        ax.set_ylim(-.03, 1.05)
    ax.grid(alpha=.18, linewidth=.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=10, length=3)
    if legend:
        ax.legend(frameon=False, ncol=5, loc="upper center",
                  bbox_to_anchor=(.5, -.28), fontsize=9,
                  columnspacing=.65, handlelength=1.25, handletextpad=.3)


def save(fig, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png"):
        path = target.with_suffix(ext)
        fig.savefig(path, bbox_inches="tight", **({"dpi": 300} if ext == ".png" else {}))
        print("Saved:", path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path,
                   default=Path("results/adaptive_sigma_dimensions_memories"))
    p.add_argument("--memories", default="10,20,40,80",
                   help="Comma-separated counts, e.g. 10,20,40,80")
    p.add_argument("--rho", type=float, default=.95)
    p.add_argument("--out", type=Path, default=Path("results/multidimensional_plots"))
    a = p.parse_args()
    counts = [int(s.strip()) for s in a.memories.split(",") if s.strip()]
    if not counts or len(set(counts)) != len(counts):
        p.error("--memories must contain distinct integer values")
    data = load_data(a.input, counts, a.rho)
    specs = [
        ("attractor_count", "Attractor count",
         "Attractor count (adaptive $\\sigma$)", "a", False,
         "adaptive_attractor_count_vs_memories"),
        ("retrieval_accuracy", "Retrieval accuracy",
         "Retrieval accuracy (adaptive $\\sigma$)", "b", True,
         "adaptive_retrieval_accuracy_vs_memories"),
    ]
    for metric, ylabel, title, panel, fraction, filename in specs:
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        fig.subplots_adjust(left=.17, right=.97, bottom=.30, top=.91)
        draw(ax, data, metric, ylabel, title, panel, counts, fraction)
        save(fig, a.out / filename)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    fig.subplots_adjust(left=.085, right=.99, bottom=.22, top=.91, wspace=.35)
    for ax, (metric, ylabel, title, panel, fraction, _) in zip(axes, specs):
        draw(ax, data, metric, ylabel, title, panel, counts, fraction, legend=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .012),
               ncol=10, frameon=False, fontsize=9, columnspacing=.7,
               handlelength=1.2, handletextpad=.25)
    save(fig, a.out / "adaptive_attractors_retrieval_horizontal")


if __name__ == "__main__":
    main()
