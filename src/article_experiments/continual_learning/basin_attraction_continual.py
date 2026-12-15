
#!/usr/bin/env python3
"""
Basin-of-attraction experiment for continual Gaussian-energy neurons.

Uses the original fixed/adaptive Neuron implementations.

Training:
    10 tasks, 5 memories/task, 1600 updates/memory/task.
    No replay.

Evaluation:
    Perturbations x + epsilon * Delta * u,
    where ||u|| = 1 and Delta is the median nearest-neighbor
    distance between original patterns.

Success:
    Autonomous relaxation returns to the same clean attractor,
    provided that attractor belongs exclusively to one memory.

Outputs:
    checkpoints/*.npz
    basin_curves.csv
    basin_per_run.csv
    basin_summary.csv

Example:
    python -u src/article_experiments/continual_learning/basin_attraction_continual.py

Evaluation only:
    python -u src/article_experiments/continual_learning/basin_attraction_continual.py \
        --eval-only
"""

import argparse
import csv
import importlib.util
import json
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

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def model_parameters(config, d):
    sigma = (
        0.20 if config == "fixed"
        else min(0.20 * np.sqrt(d / 2), 0.60)
    )

    noise_sd = 0.06 * min(
        1.0, np.sqrt(256 / d)
    )

    return dict(
        sigma=float(sigma),
        noise_sd=float(noise_sd),
        kappa=0.12,
        gamma=1.2,
        eta=0.035,
        decay=0.0,
        novelty_threshold=1.5,
        max_basis=361,
        initial_weight=0.05,
        allocation_mode=(
            "original" if config == "fixed"
            else "noise-aware"
        ),
        noise_factor=1.5,
    )


def make_model(source, d, params, centers=None):
    if centers is None:
        centers = np.empty((0, d))

    return source.Neuron(
        centers,
        params["sigma"],
        params["kappa"],
        params["gamma"],
        params["eta"],
        params["decay"],
        params["novelty_threshold"],
        params["max_basis"],
        params["initial_weight"],
        params["noise_sd"],
        params["allocation_mode"],
        params["noise_factor"],
    )


def train_model(source, config, seed, d, args):
    pattern_rng = np.random.default_rng(
        np.random.SeedSequence([seed, d, 1001])
    )

    patterns = source.make_patterns(
        pattern_rng,
        args.tasks * args.groups_per_task,
        d,
        1.7,
        0.68,
        )

    params = model_parameters(config, d)
    model = make_model(source, d, params)

    train_rng = np.random.default_rng(
        np.random.SeedSequence([seed, d, 3003])
    )

    for task in range(args.tasks):
        start = task * args.groups_per_task
        stop = start + args.groups_per_task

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
                0,
                params["noise_sd"],
                size=d,
            )
            )

            model.update(u, args.rho)

        print(
            f"TRAIN {config} seed={seed} d={d} "
            f"task={task + 1}/{args.tasks} "
            f"centers={len(model.c)}",
            flush=True,
        )

    return model, patterns, params


def checkpoint_path(out, config, seed, d):
    return (
            out / "checkpoints"
            / f"{config}_seed{seed}_d{d}.npz"
    )


def save_checkpoint(
        path, model, patterns, params, config, seed, d, args
):
    path.parent.mkdir(parents=True, exist_ok=True)

    metadata = dict(
        configuration=config,
        seed=seed,
        dimension=d,
        tasks=args.tasks,
        groups_per_task=args.groups_per_task,
        steps_per_pattern=args.steps_per_pattern,
        rho=args.rho,
        parameters=params,
    )

    np.savez_compressed(
        path,
        centers=np.asarray(model.c),
        weights=np.asarray(model.w),
        patterns=np.asarray(patterns),
        metadata=json.dumps(metadata),
    )


def load_checkpoint(path, source, config, seed, d, args):
    with np.load(path, allow_pickle=False) as data:
        centers = data["centers"].copy()
        weights = data["weights"].copy()
        patterns = data["patterns"].copy()
        metadata = json.loads(
            str(data["metadata"].item())
        )

    expected = dict(
        configuration=config,
        seed=seed,
        dimension=d,
        tasks=args.tasks,
        groups_per_task=args.groups_per_task,
        steps_per_pattern=args.steps_per_pattern,
        rho=args.rho,
        parameters=model_parameters(config, d),
    )

    if metadata != expected:
        raise ValueError(
            f"Checkpoint settings mismatch: {path}\n"
            "Use matching training arguments or a new "
            "output directory."
        )

    params = metadata["parameters"]
    model = make_model(
        source, d, params, centers=centers
    )

    if len(weights) != len(model.c):
        raise ValueError(
            f"Invalid checkpoint weights: {path}"
        )

    model.w = weights

    return model, patterns


def spacing_and_tolerance(patterns, merge_tol):
    distances = cdist(patterns, patterns)
    np.fill_diagonal(distances, np.inf)

    spacing = float(
        np.median(distances.min(axis=1))
    )

    tolerance = merge_tol * spacing

    return spacing, tolerance


def clean_attractors(model, patterns, tolerance):
    """
    Relax each original memory without perturbation.

    Group clean endpoints that converge to the same minimum.

    A clean attractor is exclusive if exactly one original
    memory maps to its group.

    The resulting mask defines the denominator of the
    conditional robustness metric.
    """
    endpoints = np.asarray([
        model.relax(x) for x in patterns
    ])

    gradients = np.asarray([
        np.linalg.norm(model.energy_grad(z)[1])
        for z in endpoints
    ])

    converged = gradients <= 1e-4

    groups = np.full(
        len(patterns), -1, dtype=int
    )

    representatives = []

    for i, z in enumerate(endpoints):
        if not converged[i]:
            continue

        assigned = -1

        for j, representative in enumerate(
                representatives
        ):
            if np.linalg.norm(
                    z - representative
            ) < tolerance:
                assigned = j
                break

        if assigned < 0:
            assigned = len(representatives)
            representatives.append(z)

        groups[i] = assigned

    counts = np.bincount(
        groups[groups >= 0],
        minlength=len(representatives),
    )

    exclusive = np.asarray([
        g >= 0 and counts[g] == 1
        for g in groups
    ], dtype=bool)

    return endpoints, exclusive, converged


def random_directions(rng, n, d):
    directions = rng.normal(
        size=(n, d)
    )

    norms = np.linalg.norm(
        directions, axis=1, keepdims=True
    )

    norms = np.maximum(norms, 1e-12)

    return directions / norms


def evaluate_basin(
        model,
        patterns,
        config,
        seed,
        d,
        args,
):
    spacing, tolerance = spacing_and_tolerance(
        patterns, args.merge_tol
    )

    clean, exclusive, converged = clean_attractors(
        model, patterns, tolerance
    )

    n_memories = len(patterns)
    n_exclusive = int(exclusive.sum())

    rng = np.random.default_rng(
        np.random.SeedSequence(
            [seed, d, 7007]
        )
    )

    # Same directions reused at every noise level.
    # This reduces Monte Carlo variation between radii.
    directions = random_directions(
        rng,
        n_memories * args.directions,
        d,
        ).reshape(
        n_memories,
        args.directions,
        d,
    )

    task_indices = (
            np.arange(n_memories)
            // args.groups_per_task
    )

    old_mask = (
            task_indices < args.tasks - 1
    )

    new_mask = ~old_mask

    curves = []

    for epsilon in args.epsilons:
        success = np.zeros(
            (n_memories, args.directions),
            dtype=bool,
        )

        for i, pattern in enumerate(patterns):
            if not exclusive[i]:
                continue

            for j in range(args.directions):
                cue = (
                        pattern
                        + epsilon
                        * spacing
                        * directions[i, j]
                )

                z = model.relax(cue)

                distance = np.linalg.norm(
                    z - clean[i]
                )

                success[i, j] = (
                        distance <= tolerance
                )

        def metrics(mask):
            total = int(
                mask.sum() * args.directions
            )

            if total == 0:
                return np.nan

            return float(
                success[mask].sum() / total
            )

        unconditional = metrics(
            np.ones(n_memories, dtype=bool)
        )

        conditional = metrics(exclusive)

        old_unconditional = metrics(old_mask)
        new_unconditional = metrics(new_mask)

        old_conditional = metrics(
            old_mask & exclusive
        )

        new_conditional = metrics(
            new_mask & exclusive
        )

        row = dict(
            configuration=config.capitalize(),
            seed=seed,
            dimension=d,
            epsilon=float(epsilon),
            absolute_radius=float(
                epsilon * spacing
            ),
            n_memories=n_memories,
            n_clean_converged=int(
                converged.sum()
            ),
            n_clean_exclusive=n_exclusive,
            n_centers=len(model.c),
            spacing=spacing,
            tolerance=tolerance,
            directions=args.directions,
            retrieval_all=unconditional,
            retrieval_conditional=conditional,
            old_retrieval_all=old_unconditional,
            new_retrieval_all=new_unconditional,
            old_retrieval_conditional=old_conditional,
            new_retrieval_conditional=new_conditional,
        )

        curves.append(row)

        print(
            f"BASIN {config} seed={seed} d={d} "
            f"eps={epsilon:.3f} "
            f"all={unconditional:.4f} "
            f"conditional={conditional:.4f} "
            f"exclusive={n_exclusive}/{n_memories}",
            flush=True,
        )

    return curves


def epsilon50(epsilons, retrieval):
    """
    First crossing of conditional retrieval <= 0.5.

    Linear interpolation between tested radii.

    Returns NaN if no crossing occurs.
    """
    x = np.asarray(epsilons, dtype=float)
    y = np.asarray(retrieval, dtype=float)

    valid = np.isfinite(y)

    x = x[valid]
    y = y[valid]

    if len(x) == 0:
        return np.nan

    if y[0] <= 0.5:
        return float(x[0])

    for i in range(1, len(x)):
        if y[i] <= 0.5 and y[i - 1] > 0.5:
            x0, x1 = x[i - 1], x[i]
            y0, y1 = y[i - 1], y[i]

            if y1 == y0:
                return float(x1)

            return float(
                x0 + (0.5 - y0)
                * (x1 - x0) / (y1 - y0)
            )

    return np.nan


def robustness_auc(epsilons, retrieval):
    x = np.asarray(epsilons, dtype=float)
    y = np.asarray(retrieval, dtype=float)

    if len(x) < 2 or not np.all(
            np.isfinite(y)
    ):
        return np.nan

    width = x[-1] - x[0]

    if width <= 0:
        return np.nan

    return float(
        np.trapezoid(y, x) / width
    )


def summarize_run(curves):
    first = curves[0]

    eps = [
        r["epsilon"] for r in curves
    ]

    conditional = [
        r["retrieval_conditional"]
        for r in curves
    ]

    unconditional = [
        r["retrieval_all"]
        for r in curves
    ]

    return dict(
        configuration=first["configuration"],
        seed=first["seed"],
        dimension=first["dimension"],
        n_centers=first["n_centers"],
        n_clean_exclusive=first["n_clean_exclusive"],
        clean_retrieval=unconditional[0],
        epsilon50=epsilon50(eps, conditional),
        epsilon50_censored=int(
            np.isfinite(conditional[-1])
            and conditional[-1] > 0.5
        ),
        auc_all=robustness_auc(
            eps, unconditional
        ),
        auc_conditional=robustness_auc(
            eps, conditional
        ),
        auc_old_conditional=robustness_auc(
            eps,
            [
                r["old_retrieval_conditional"]
                for r in curves
            ],
        ),
        auc_new_conditional=robustness_auc(
            eps,
            [
                r["new_retrieval_conditional"]
                for r in curves
            ],
        ),
    )


def aggregate_runs(runs):
    metrics = [
        "n_centers",
        "n_clean_exclusive",
        "clean_retrieval",
        "epsilon50",
        "auc_all",
        "auc_conditional",
        "auc_old_conditional",
        "auc_new_conditional",
    ]

    summary = []

    configurations = sorted({
        r["configuration"] for r in runs
    })

    dimensions = sorted({
        r["dimension"] for r in runs
    })

    for config in configurations:
        for d in dimensions:
            subset = [
                r for r in runs
                if r["configuration"] == config
                   and r["dimension"] == d
            ]

            if not subset:
                continue

            row = dict(
                configuration=config,
                dimension=d,
                n_seeds=len(subset),
                n_epsilon50_censored=sum(
                    r["epsilon50_censored"]
                    for r in subset
                ),
            )

            for metric in metrics:
                values = np.asarray([
                    r[metric] for r in subset
                ], dtype=float)

                values = values[
                    np.isfinite(values)
                ]

                row[metric + "_mean"] = (
                    float(values.mean())
                    if len(values) else np.nan
                )

                row[metric + "_sd"] = (
                    float(values.std(ddof=1))
                    if len(values) > 1 else np.nan
                )

                row[metric + "_n"] = len(values)

            summary.append(row)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--script-dir",
        type=Path,
        default=Path(
            "src/article_experiments/continual_learning"
        ),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "results/article/basin_attraction"
        ),
    )

    parser.add_argument(
        "--dims",
        default="4,8,16,32,64,128,256,512",
    )

    parser.add_argument(
        "--seeds",
        default="0,1,2,3,4",
    )

    parser.add_argument(
        "--configurations",
        default="fixed,adaptive",
    )

    parser.add_argument(
        "--tasks", type=int, default=10
    )

    parser.add_argument(
        "--groups-per-task",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--steps-per-pattern",
        type=int,
        default=1600,
    )

    parser.add_argument(
        "--rho",
        type=float,
        default=0.95,
    )

    parser.add_argument(
        "--directions",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--epsilons",
        default=(
            "0,0.05,0.10,0.15,0.20,"
            "0.30,0.40,0.50,0.75,1.0"
        ),
    )

    parser.add_argument(
        "--merge-tol",
        type=float,
        default=0.08,
    )

    parser.add_argument(
        "--eval-only",
        action="store_true",
    )

    parser.add_argument(
        "--retrain",
        action="store_true",
    )

    args = parser.parse_args()

    if args.eval_only and args.retrain:
        parser.error(
            "--eval-only and --retrain are incompatible"
        )

    if args.directions < 1:
        parser.error("--directions must be >= 1")

    args.dims = [
        int(x) for x in args.dims.split(",")
    ]

    args.seeds = [
        int(x) for x in args.seeds.split(",")
    ]

    args.configurations = [
        x.strip().lower()
        for x in args.configurations.split(",")
    ]

    args.epsilons = sorted(set(
        float(x)
        for x in args.epsilons.split(",")
    ))

    if (
            not args.epsilons
            or args.epsilons[0] != 0
            or any(x < 0 for x in args.epsilons)
    ):
        parser.error(
            "--epsilons must contain 0 and "
            "nonnegative values"
        )

    args.out.mkdir(
        parents=True, exist_ok=True
    )

    all_curves = []
    all_runs = []

    for config in args.configurations:
        if config not in ("fixed", "adaptive"):
            parser.error(
                "Invalid configuration: " + config
            )

        source_path = args.script_dir / (
            f"one_neuron_{config}_sigma_continual.py"
        )

        if not source_path.exists():
            parser.error(
                f"Missing source: {source_path}"
            )

        source = load_module(
            source_path,
            "source_" + config,
            )

        for seed in args.seeds:
            for d in args.dims:
                checkpoint = checkpoint_path(
                    args.out, config, seed, d
                )

                if checkpoint.exists() and not args.retrain:
                    model, patterns = load_checkpoint(
                        checkpoint,
                        source,
                        config,
                        seed,
                        d,
                        args,
                    )

                    print(
                        f"LOADED {checkpoint}",
                        flush=True,
                    )

                else:
                    if args.eval_only:
                        raise FileNotFoundError(
                            f"Missing checkpoint: {checkpoint}"
                        )

                    model, patterns, params = train_model(
                        source,
                        config,
                        seed,
                        d,
                        args,
                    )

                    save_checkpoint(
                        checkpoint,
                        model,
                        patterns,
                        params,
                        config,
                        seed,
                        d,
                        args,
                    )

                    print(
                        f"SAVED {checkpoint}",
                        flush=True,
                    )

                curves = evaluate_basin(
                    model,
                    patterns,
                    config,
                    seed,
                    d,
                    args,
                )

                run = summarize_run(curves)

                all_curves.extend(curves)
                all_runs.append(run)

                # Incremental saving after every run.
                save_csv(
                    args.out / "basin_curves.csv",
                    all_curves,
                    )

                save_csv(
                    args.out / "basin_per_run.csv",
                    all_runs,
                    )

                save_csv(
                    args.out / "basin_summary.csv",
                    aggregate_runs(all_runs),
                    )

                print(
                    f"FINAL {config} seed={seed} d={d} "
                    f"clean={run['clean_retrieval']:.4f} "
                    f"AUC={run['auc_conditional']:.4f} "
                    f"eps50={run['epsilon50']:.4f}",
                    flush=True,
                )

    print(
        f"\nFinished. Results: {args.out.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
