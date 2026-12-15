
#!/usr/bin/env python3
"""Hessian spectrum analysis for continual Gaussian-energy neurons.

Run from project root:
python -u src/article_experiments/continual_learning/hessian_continual_analysis.py

Outputs:
results/article/hessian_continual/
    per_minimum.csv
    per_run.csv
    summary.csv
"""

import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def spectrum(model, z):
    """Full analytical Hessian spectrum, using low-rank structure."""
    delta = z - model.c
    wf = model.w * model.phi(z)

    if np.any(wf < -1e-12):
        eig = np.linalg.eigvalsh(model.hessian(z))
    else:
        a = model.kappa + wf.sum() / model.sigma**2
        B = (
                delta
                * np.sqrt(np.maximum(wf, 0))[:, None]
                / model.sigma**2
        )

        if len(B) < model.d:
            gram_eig = np.linalg.eigvalsh(B @ B.T)
            eig = np.concatenate([
                a - gram_eig[::-1],
                np.full(model.d - len(B), a)
            ])
        else:
            eig = np.linalg.eigvalsh(model.hessian(z))

    eig.sort()
    return eig


def analyze(
        model, patterns, source, seed, d, rho,
        merge_tol, extra_starts, radius, rng
):
    clean = np.array([model.retrieve(p) for p in patterns])

    distances = cdist(patterns, patterns)
    np.fill_diagonal(distances, np.inf)
    spacing = float(np.median(distances.min(axis=1)))
    tol = merge_tol * spacing

    starts = np.concatenate([
        patterns,
        model.c,
        clean,
        source.sample_domain(rng, extra_starts, d, radius)
    ])

    minima = []

    for x in starts:
        z = model.relax(x)
        _, grad = model.energy_grad(z)

        if np.linalg.norm(grad) > 1e-4:
            continue

        if spectrum(model, z)[0] <= 1e-6:
            continue

        if not any(np.linalg.norm(z - v) < tol for v in minima):
            minima.append(z)

    minima = np.asarray(minima).reshape(-1, d)

    labels = np.full(len(patterns), -1, dtype=int)

    if len(minima):
        distances = cdist(clean, minima)
        nearest = distances.argmin(axis=1)

        labels = np.where(
            distances[np.arange(len(clean)), nearest] <= 2 * tol,
            nearest,
            -1
        )

    counts = np.bincount(
        labels[labels >= 0],
        minlength=len(minima)
    )

    exclusive = np.array([
        j >= 0 and counts[j] == 1
        for j in labels
    ])

    per_minimum = []

    for i, z in enumerate(minima):
        eig = spectrum(model, z)

        lam_min = float(eig[0])
        lam_max = float(eig[-1])

        assigned = np.flatnonzero(labels == i)

        per_minimum.append(dict(
            configuration=source.CONFIG_LABEL,
            seed=seed,
            dimension=d,
            rho=rho,
            minimum_id=i,
            assigned_memories=len(assigned),
            exclusive=int(len(assigned) == 1),
            lambda_min=lam_min,
            lambda_max=lam_max,
            condition_number=(
                lam_max / lam_min
                if lam_min > 1e-6 else np.nan
            ),
            positive_definite=int(lam_min > 1e-6),
            grad_norm=float(
                np.linalg.norm(model.energy_grad(z)[1])
            ),
            energy=model.energy_grad(z)[0]
        ))

    def avg(key, subset):
        values = np.asarray(
            [r[key] for r in subset],
            dtype=float
        )
        values = values[np.isfinite(values)]
        return float(values.mean()) if len(values) else np.nan

    exclusive_minima = [
        r for r in per_minimum if r["exclusive"]
    ]

    run = dict(
        configuration=source.CONFIG_LABEL,
        seed=seed,
        dimension=d,
        rho=rho,
        n_centers=len(model.c),
        n_detected_minima=len(minima),
        n_exclusive_memories=int(exclusive.sum()),
        pd_fraction=avg("positive_definite", per_minimum),
        lambda_min_mean=avg("lambda_min", per_minimum),
        lambda_max_mean=avg("lambda_max", per_minimum),
        condition_number_mean=avg(
            "condition_number", per_minimum
        ),
        exclusive_lambda_min_mean=avg(
            "lambda_min", exclusive_minima
        ),
        exclusive_lambda_max_mean=avg(
            "lambda_max", exclusive_minima
        ),
        exclusive_condition_number_mean=avg(
            "condition_number", exclusive_minima
        )
    )

    return per_minimum, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--script-dir",
        type=Path,
        default=Path(
            "src/article_experiments/continual_learning"
        )
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/article/hessian_continual")
    )
    parser.add_argument(
        "--dims",
        default="4,8,16,32,64,128,256,512"
    )
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument(
        "--configurations",
        default="fixed,adaptive"
    )
    parser.add_argument("--tasks", type=int, default=10)
    parser.add_argument(
        "--groups-per-task", type=int, default=5
    )
    parser.add_argument(
        "--steps-per-pattern", type=int, default=1600
    )
    parser.add_argument("--extra-starts", type=int, default=100)
    parser.add_argument("--merge-tol", type=float, default=0.08)

    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    dims = [int(v) for v in args.dims.split(",")]
    seeds = [int(v) for v in args.seeds.split(",")]
    configurations = [
        v.strip() for v in args.configurations.split(",")
    ]

    all_minima = []
    all_runs = []

    for config in configurations:
        if config not in ("fixed", "adaptive"):
            parser.error(
                "Configurations must be fixed and/or adaptive"
            )

        script = args.script_dir / (
            f"one_neuron_{config}_sigma_continual.py"
        )

        if not script.exists():
            parser.error(f"Missing {script}")

        source = load_module(script, "original_" + config)
        source.CONFIG_LABEL = config.capitalize()

        for seed in seeds:
            for d in dims:
                rng = np.random.default_rng(
                    np.random.SeedSequence([seed, d, 1001])
                )

                try:
                    patterns = source.make_patterns(
                        rng,
                        args.tasks * args.groups_per_task,
                        d,
                        1.7,
                        0.68
                    )
                except RuntimeError as exc:
                    print(
                        f"SKIP {config} seed={seed} "
                        f"d={d}: {exc}",
                        flush=True
                    )
                    continue

                sigma = (
                    0.20 if config == "fixed"
                    else min(0.20 * np.sqrt(d / 2), 0.60)
                )

                noise_sd = (
                        0.06 * min(1.0, np.sqrt(256 / d))
                )

                model = source.Neuron(
                    np.empty((0, d)),
                    sigma,
                    0.12,     # kappa
                    1.2,      # gamma
                    0.035,    # eta
                    0.0,      # decay
                    1.5,      # novelty threshold
                    361,      # max basis
                    0.05,     # initial weight
                    noise_sd,
                    (
                        "original" if config == "fixed"
                        else "noise-aware"
                    ),
                    1.5
                )

                train_rng = np.random.default_rng(
                    np.random.SeedSequence([seed, d, 3003])
                )

                for task in range(1, args.tasks + 1):
                    start = (
                            (task - 1) * args.groups_per_task
                    )
                    stop = task * args.groups_per_task

                    steps = (
                            args.groups_per_task
                            * args.steps_per_pattern
                    )

                    for _ in range(steps):
                        idx = int(
                            train_rng.integers(start, stop)
                        )

                        u = (
                                patterns[idx]
                                + train_rng.normal(
                            0, noise_sd, size=d
                        )
                        )

                        model.update(u, 0.95)

                    print(
                        f"{config} seed={seed} d={d} "
                        f"task={task}/{args.tasks} "
                        f"centers={len(model.c)}",
                        flush=True
                    )

                eval_rng = np.random.default_rng(
                    np.random.SeedSequence(
                        [seed, d, 9500, 4004]
                    )
                )

                minima, run = analyze(
                    model,
                    patterns,
                    source,
                    seed,
                    d,
                    0.95,
                    args.merge_tol,
                    args.extra_starts,
                    1.7,
                    eval_rng
                )

                all_minima.extend(minima)
                all_runs.append(run)

                save_csv(
                    args.out / "per_minimum.csv",
                    all_minima
                )
                save_csv(
                    args.out / "per_run.csv",
                    all_runs
                )

                print(
                    f"FINAL minima="
                    f"{run['n_detected_minima']} "
                    f"exclusive="
                    f"{run['n_exclusive_memories']} "
                    f"lambda_min="
                    f"{run['lambda_min_mean']:.5g}",
                    flush=True
                )

    summaries = []

    for config in configurations:
        for d in dims:
            subset = [
                r for r in all_runs
                if r["configuration"].lower() == config
                   and r["dimension"] == d
            ]

            if not subset:
                continue

            row = dict(
                configuration=config.capitalize(),
                dimension=d,
                n_seeds=len(subset)
            )

            for key in list(subset[0])[4:]:
                values = np.array(
                    [r[key] for r in subset],
                    dtype=float
                )
                values = values[np.isfinite(values)]

                row[key + "_mean"] = (
                    float(values.mean())
                    if len(values) else np.nan
                )
                row[key + "_sd"] = (
                    float(values.std(ddof=1))
                    if len(values) > 1 else np.nan
                )

            summaries.append(row)

    save_csv(args.out / "summary.csv", summaries)

    print(
        "Saved results to:",
        args.out.resolve(),
        flush=True
    )


if __name__ == "__main__":
    main()
