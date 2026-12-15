#!/usr/bin/env python3
"""Summarize heterogeneous_noise_core.py outputs and create two paper figures."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

FAMILIES = ["gaussian", "laplace", "student_t", "skewed", "uniform"]
CONDITIONS = ["gaussian_control", "mixed"]
COLORS = {"gaussian_control": "#2563a6", "mixed": "#c0392b"}
LABELS = {"gaussian_control": "Gaussian-only", "mixed": "Heterogeneous"}
METRICS = ["retrieval", "classification", "conditional_retrieval", "valid", "exclusive", "centers"]

def summary(g, group_cols, metrics):
    rows = []
    for key, sub in g.groupby(group_cols, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        item = dict(zip(group_cols, key))
        item["n_seeds"] = sub["seed"].nunique()
        for metric in metrics:
            v = pd.to_numeric(sub[metric], errors="coerce").dropna()
            item[f"{metric}_mean"] = v.mean() if len(v) else np.nan
            item[f"{metric}_sd"] = v.std(ddof=1) if len(v)>1 else np.nan
        rows.append(item)
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True, help="Folder containing per_seed.csv")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    out = a.out or a.input / "figures"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.input / "per_seed.csv")
    required = {"seed", "dimension", "condition", "test_family", *METRICS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df[df.condition.isin(CONDITIONS)].copy()
    if df.empty:
        raise ValueError("No recognized conditions in per_seed.csv")
    # Seed is the independent unit. First average the five noise families
    # within each seed, THEN calculate SD across seeds.
    seed_avg = df.groupby(["seed", "dimension", "condition"], as_index=False)[METRICS].mean()
    main_stats = summary(seed_avg, ["dimension", "condition"], METRICS)
    family_stats = summary(df, ["dimension", "condition", "test_family"], METRICS)
    seed_avg.to_csv(out / "seed_averages.csv", index=False)
    main_stats.to_csv(out / "main_stats.csv", index=False)
    family_stats.to_csv(out / "family_stats.csv", index=False)

    # Paired seed-level difference: mixed - Gaussian, matched by seed and dimension.
    paired = seed_avg.pivot(index=["seed", "dimension"], columns="condition", values="retrieval")
    paired = paired.dropna(subset=CONDITIONS)
    paired = paired.assign(delta_retrieval=paired["mixed"] - paired["gaussian_control"])
    paired.reset_index()[["seed", "dimension", "delta_retrieval"]].to_csv(
        out / "paired_seed_deltas.csv", index=False)
    delta_stats = summary(paired.reset_index(), ["dimension"], ["delta_retrieval"])
    delta_stats.to_csv(out / "delta_stats.csv", index=False)

    # Table 1: one row per dimension, with average retrieval, paired delta,
    # and valid memories for both conditions.
    main = main_stats.pivot(index="dimension", columns="condition")
    rows = []
    for d in sorted(df.dimension.unique()):
        item = {"dimension": d}
        for cond in CONDITIONS:
            for metric in ["retrieval", "valid"]:
                for stat in ["mean", "sd"]:
                    key = (f"{metric}_{stat}", cond)
                    item[f"{metric}_{stat}_{cond}"] = main.loc[d, key] if key in main.columns and d in main.index else np.nan
        dd = delta_stats.loc[delta_stats.dimension == d]
        item["delta_retrieval_mean"] = dd.delta_retrieval_mean.iloc[0] if len(dd) else np.nan
        item["delta_retrieval_sd"] = dd.delta_retrieval_sd.iloc[0] if len(dd) else np.nan
        rows.append(item)
    pd.DataFrame(rows).to_csv(out / "paper_table.csv", index=False)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.bbox": "tight"})
    # Plot 1: mean retrieval over evaluation families, ± seed SD.
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for cond in CONDITIONS:
        sub = main_stats[main_stats.condition == cond].sort_values("dimension")
        x = np.arange(len(sub))
        y = sub.retrieval_mean.to_numpy(float)
        sd = sub.retrieval_sd.fillna(0).to_numpy(float)
        ax.plot(x, y, "-o", color=COLORS[cond], lw=2, ms=5, label=LABELS[cond])
        ax.fill_between(x, np.maximum(0,y-sd), np.minimum(1,y+sd),
                        color=COLORS[cond], alpha=.14)
    dims = sorted(df.dimension.unique())
    ax.set_xticks(np.arange(len(dims)), [str(d) for d in dims])
    ax.set(xlabel="Representation dimension $d$", ylabel="Unconditional retrieval accuracy",
           ylim=(-.035, 1.035))
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"01_retrieval_by_dimension.{ext}", dpi=a.dpi)
    plt.close(fig)

    # Plot 2: paired heatmaps (identical 0-1 scales); blue = control, red = mixed.
    families = [f for f in FAMILIES if f in set(df.test_family)]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), sharex=True, sharey=True)
    for ax, cond, cmap in zip(axes, CONDITIONS, ["Blues", "Reds"]):
        sub = family_stats[family_stats.condition == cond]
        matrix = sub.pivot(index="dimension", columns="test_family", values="retrieval_mean")
        matrix = matrix.reindex(index=dims, columns=families)
        img = ax.imshow(matrix.to_numpy(float), cmap=cmap, vmin=0, vmax=1,
                        origin="lower", aspect="auto", interpolation="nearest")
        ax.set_xticks(np.arange(len(families)), ["Gaussian", "Laplace", "Student-t", "Skewed", "Uniform"][:len(families)],
                      rotation=35, ha="right")
        ax.set_yticks(np.arange(len(dims)), [str(d) for d in dims])
        ax.set_title(LABELS[cond], color=COLORS[cond], fontweight="bold")
        ax.set_xlabel("Evaluation noise")
        for i in range(len(dims)):
            for j in range(len(families)):
                v = matrix.iloc[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if v > .63 else "#202020")
    axes[0].set_ylabel("Representation dimension $d$")
    fig.subplots_adjust(bottom=.22, right=.88, wspace=.12)
    cax = fig.add_axes([.90, .22, .018, .66])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,1), cmap="Greys"), cax=cax)
    cb.set_label("Mean retrieval accuracy")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"02_noise_family_heatmaps.{ext}", dpi=a.dpi)
    plt.close(fig)
    print(f"Saved stats and figures to: {out.resolve()}")
    print("Files: paper_table.csv, main_stats.csv, family_stats.csv, delta_stats.csv,")
    print("       seed_averages.csv, paired_seed_deltas.csv, 01_*.png/pdf, 02_*.png/pdf")

if __name__ == "__main__":
    main()
