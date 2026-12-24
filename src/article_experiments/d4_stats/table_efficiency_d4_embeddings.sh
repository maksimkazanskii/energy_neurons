#!/usr/bin/env bash
set -euo pipefail
cd "${1:-.}"

python - <<'PY'
from pathlib import Path
import pandas as pd
import numpy as np
import itertools

ROOT = Path("results/article/d4_full")
EMBED = Path("results/article/cifar100_embeddings_gallery_free_raw_two_params")
OUT = EMBED / "tables"

N = 5000
B = 256 * 1024
SEEDS = range(5)

DATASETS = {
    "Omniglot": ROOT / "omniglot/reference",
    "CIFAR-100 embeddings": EMBED / "reference",
}

MODELS = {
    "identity": "Identity",
    "mean": "Running Mean",
    "knn": "kNN",
    "rbf": "RBF",
    "local_rbf": "Local RBF",
    "hopfield_iter": "Hopfield",
    "local_hopfield": "Local Hopfield",
    "fkm": "FKM",
    "ae": "AE",
    "ae_replay": "AE-Replay",
    "energy": "EN",
    "energy_m": "EN-M",
    "energy_n": "EN-N",
    "energy_mn": "EN-MN",
    "energy_mn_nohebb": "EN-MN-NoHebb",
}

CONDITIONS = {
    "Omniglot": set(itertools.product([0, .5, 1, 1.5, 2, 3], [0, .5, .75, .9, .95])),
    "CIFAR-100 embeddings": set(itertools.product([0, .02, .025, .03, .04, .05], [0, .001, .0025, .005, .0075])),
}

records = []

for dataset, root in DATASETS.items():
    for model, label in MODELS.items():
        if dataset == "Omniglot" and model == "mean":
            continue
        for seed in SEEDS:

            path = root / f"{model}_{seed}.csv"

            if not path.exists():
                raise FileNotFoundError(path)

            d = pd.read_csv(path)
            d = d[d["seen"] == N].copy()

            if len(d) != 30:
                raise ValueError(
                    f"{path}: expected 30 conditions"
                )

            if set(zip(d.noise, d["mask"])) != CONDITIONS[dataset]:
                raise ValueError(
                    f"{path}: incorrect corruption grid"
                )

            if not (d["model"] == model).all():
                raise ValueError(f"{path}: wrong model")

            if not (d["seed"] == seed).all():
                raise ValueError(f"{path}: wrong seed")

            cols = [
                "bytes", "update_seconds",
                "query_seconds", "queries"
            ]

            if not np.isfinite(d[cols].to_numpy()).all():
                raise ValueError(f"{path}: invalid values")

            if (d[cols] < 0).any().any():
                raise ValueError(f"{path}: negative values")

            if d["bytes"].max() > B:
                raise ValueError(f"{path}: budget exceeded")

            if d["bytes"].nunique() != 1:
                raise ValueError(
                    f"{path}: inconsistent storage"
                )

            if d["update_seconds"].nunique() != 1:
                raise ValueError(
                    f"{path}: inconsistent update timing"
                )

            queries = d["queries"].sum()

            if (d["queries"] <= 0).any():
                raise ValueError(f"{path}: no queries")

            storage = d["bytes"].iloc[0] / 1024

            update_ms = (
                1000 * d["update_seconds"].iloc[0] / N
            )

            eval_ms = (
                1000 * d["query_seconds"].sum() / queries
            )

            records.append({
                "Dataset": dataset,
                "Model": model,
                "Label": label,
                "Seed": seed,
                "Storage_KiB": storage,
                "Update_ms": update_ms,
                "Eval_ms": eval_ms,
                "Source": str(path),
            })

raw = pd.DataFrame(records)
assert len(raw) == 145
assert not raw.duplicated(["Dataset", "Model", "Seed"]).any()
assert (raw.groupby(["Dataset", "Model"]).size() == 5).all()
OUT.mkdir(parents=True, exist_ok=True)

raw.to_csv(
    OUT / "efficiency_per_seed.csv",
    index=False
)

summary = (
    raw.groupby(["Dataset", "Model"], sort=False)
    .agg(
        Seeds=("Seed", "count"),
        Storage=("Storage_KiB", "mean"),
        Storage_SD=("Storage_KiB", "std"),
        Update=("Update_ms", "mean"),
        Update_SD=("Update_ms", "std"),
        Eval=("Eval_ms", "mean"),
        Eval_SD=("Eval_ms", "std"),
    )
    .reset_index()
)

summary.to_csv(
    OUT / "table_efficiency.csv",
    index=False
)

def format_pm(mean, sd, decimals=3):
    return (
        f"${mean:.{decimals}f}"
        rf"\pm{sd:.{decimals}f}$"
    )

def cells(dataset, model):
    if dataset == "Omniglot" and model == "mean":
        return ["--"] * 3
    r = summary[
        (summary.Dataset == dataset)
        & (summary.Model == model)
    ].iloc[0]

    if r.Storage_SD > 1e-10:
        storage = format_pm(
            r.Storage, r.Storage_SD, 3
        )
    else:
        storage = f"${r.Storage:.3f}$"

    return [
        storage,
        format_pm(r.Update, r.Update_SD),
        format_pm(r.Eval, r.Eval_SD),
    ]

lines = [
    r"\begin{table*}[t]",
    r"\centering",
    r"\scriptsize",
    r"\setlength{\tabcolsep}{6pt}",
    r"\renewcommand{\arraystretch}{1.15}",
    r"\begin{tabular}{lcccccc}",
    r"\toprule",
    r"& \multicolumn{3}{c}{Omniglot}",
    r"& \multicolumn{3}{c}{CIFAR-100 embeddings} \\",
    r"\cmidrule(lr){2-4}",
    r"\cmidrule(lr){5-7}",
    r"Model & Storage & Update & Eval.",
    r"& Storage & Update & Eval. \\",
    r"& (KiB) & (ms) & (ms)",
    r"& (KiB) & (ms) & (ms) \\",
    r"\midrule",
]

for model, label in MODELS.items():

    if model == "energy":
        lines.append(r"\midrule")

    values = (
        cells("Omniglot", model)
        + cells("CIFAR-100 embeddings", model)
    )

    lines.append(
        label + " & " + " & ".join(values) + r" \\"
    )

lines.extend([
    r"\bottomrule",
    r"\end{tabular}",
    r"\caption{",
    r"Persistent storage and computational costs",
    r"at $N=5000$ and $B=256$~KiB.",
    r"Both datasets use independently tuned",
    r"hyperparameters.",
    r"Update time is reported per acquired observation,",
    r"while evaluation time is reported per query across",
    r"all 30 corruption conditions at the final checkpoint",
    r"Evaluation includes reconstruction and metric computation,",
    r"with gallery matching only for Omniglot.",
    r"CIFAR-100 uses precomputed embeddings; feature extraction",
    r"time and frozen encoder storage are excluded.",
    r"Identity has no persistent associative storage.",
    r"Running Mean was evaluated only on CIFAR-100.",
    r"Computational timings are reported as mean",
    r"$\pm$ standard deviation across five seeds.",
    r"Storage is reported as a mean, with standard",
    r"deviation included when it varies across seeds.",
    r"}",
    r"\label{tab:memory_efficiency}",
    r"\end{table*}",
])

latex = "\n".join(lines) + "\n"

(OUT / "table_efficiency.tex").write_text(latex)

print(latex)
print(f"Processed {len(raw)} seed-level results.")
print(f"Saved results to {OUT}")

PY
