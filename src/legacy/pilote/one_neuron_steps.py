
#!/usr/bin/env python3
"""
Sequential Hebbian-like energy landscape experiment.

Internal dimension: d = 2
Landscape capacity: 30 Gaussian basis functions
Input groups: 3 -> 6 -> 9 -> 12 -> 15
Steps per stage: 1600
Snapshots: 3 per stage = 15 images

No predefined energy minima. The 30 basis centers are fixed,
but the actual minima emerge from the learned energy landscape.

Learning is clamped: z = u. No autonomous recurrent relaxation yet.

Usage:
    pip install numpy scipy matplotlib

    python sequential_energy_2d.py \
        --out results/sequential_2d
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import minimum_filter


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/sequential_2d")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps-per-stage", type=int, default=1600)
    parser.add_argument("--sigma", type=float, default=0.35)
    parser.add_argument("--eta", type=float, default=0.025)
    parser.add_argument("--decay", type=float, default=0.001)
    parser.add_argument("--kappa", type=float, default=0.12)
    parser.add_argument("--noise", type=float, default=0.06)
    parser.add_argument("--grid-size", type=int, default=180)
    return parser.parse_args()


class EnergyNeuron2D:
    def __init__(self, centers, sigma, eta, decay, kappa):
        self.centers = centers
        self.sigma = sigma
        self.eta = eta
        self.decay = decay
        self.kappa = kappa
        self.weights = np.zeros(len(centers))

    def features(self, z):
        z = np.asarray(z)
        delta = z[..., None, :] - self.centers
        dist2 = np.sum(delta**2, axis=-1)
        return np.exp(-dist2 / (2 * self.sigma**2))

    def energy(self, z):
        z = np.asarray(z)
        quadratic = 0.5 * self.kappa * np.sum(z**2, axis=-1)
        return quadratic - self.features(z) @ self.weights

    def learn(self, u):
        # Clamped neuron: z = u
        z = u

        pre = self.features(u)
        post = self.features(z)

        # Hebbian-like local coactivity update
        self.weights *= (1.0 - self.decay)
        self.weights += self.eta * pre * post


def make_input_groups(rng, n=15):
    """
    Create 15 fixed input groups in 2D.

    Groups are randomly distributed with minimum separation.
    No ring initialization.
    """
    groups = []
    min_distance = 0.68

    for _ in range(n):
        for attempt in range(20000):
            candidate = rng.uniform(-1.7, 1.7, size=2)

            if all(
                    np.linalg.norm(candidate - p) >= min_distance
                    for p in groups
            ):
                groups.append(candidate)
                break
        else:
            raise RuntimeError(
                "Could not place input groups. "
                "Reduce minimum separation."
            )

    return np.array(groups)


def make_basis_centers(rng, n=30):
    """
    Fixed Gaussian basis locations, not predefined minima.
    """
    return rng.uniform(-2.1, 2.1, size=(n, 2))


def energy_grid(neuron, X, Y):
    points = np.stack([X, Y], axis=-1)
    return neuron.energy(points)


def detect_minima(E, X, Y, prominence=0.025):
    """
    Approximate local minima on a 2D grid.

    This is a grid-based diagnostic, not an exact
    continuous stationary-point solver.
    """
    neighborhood = minimum_filter(E, size=5, mode="nearest")
    mask = np.isclose(E, neighborhood, atol=1e-10)

    # Ignore boundaries
    mask[:3, :] = False
    mask[-3:, :] = False
    mask[:, :3] = False
    mask[:, -3:] = False

    candidates = np.argwhere(mask)
    minima = []

    for iy, ix in candidates:
        y0 = max(0, iy - 8)
        y1 = min(E.shape[0], iy + 9)
        x0 = max(0, ix - 8)
        x1 = min(E.shape[1], ix + 9)

        local = E[y0:y1, x0:x1]
        depth = np.max(local) - E[iy, ix]

        if depth >= prominence:
            minima.append((X[iy, ix], Y[iy, ix], E[iy, ix]))

    return np.array(minima).reshape(-1, 3)


def save_snapshot(
        neuron,
        groups,
        active_groups,
        X,
        Y,
        stage,
        step_in_stage,
        global_step,
        snapshot_index,
        out_dir,
):
    E = energy_grid(neuron, X, Y)
    minima = detect_minima(E, X, Y)

    fig, ax = plt.subplots(figsize=(7, 6))

    contour = ax.contourf(
        X, Y, E,
        levels=45,
        cmap="viridis"
    )

    ax.contour(
        X, Y, E,
        levels=18,
        colors="white",
        linewidths=0.35,
        alpha=0.35
    )

    fig.colorbar(contour, ax=ax, label="Energy")

    # All 15 input groups
    ax.scatter(
        groups[:, 0],
        groups[:, 1],
        marker="x",
        s=35,
        c="gray",
        alpha=0.35,
        label="All input groups"
    )

    # Currently active groups
    ax.scatter(
        groups[:active_groups, 0],
        groups[:active_groups, 1],
        marker="x",
        s=85,
        c="red",
        linewidths=2,
        label="Active input groups"
    )

    # Detected energy minima
    if len(minima):
        ax.scatter(
            minima[:, 0],
            minima[:, 1],
            s=45,
            c="cyan",
            edgecolors="black",
            linewidths=0.6,
            label=f"Detected minima: {len(minima)}"
        )

    ax.set(
        xlim=(-2.3, 2.3),
        ylim=(-2.3, 2.3),
        xlabel="Internal state z₁",
        ylabel="Internal state z₂",
        title=(
            f"Stage {stage}/5 | Groups={active_groups}/15\n"
            f"Step {global_step} "
            f"(stage step {step_in_stage}) | "
            f"Minima={len(minima)}"
        )
    )

    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()

    filename = (
        f"snapshot_{snapshot_index:02d}"
        f"_stage{stage}"
        f"_step{global_step:05d}.png"
    )

    fig.savefig(out_dir / filename, dpi=180)
    plt.close(fig)

    return {
        "snapshot": snapshot_index,
        "stage": stage,
        "global_step": global_step,
        "stage_step": step_in_stage,
        "active_groups": active_groups,
        "detected_minima": len(minima),
        "energy_min": float(E.min()),
        "energy_max": float(E.max()),
        "filename": filename,
    }


def save_evolution_grid(snapshot_paths, out_dir):
    """
    Create a 5 x 3 summary:
    rows = learning stages
    columns = three snapshots per stage
    """
    fig, axes = plt.subplots(
        5, 3,
        figsize=(15, 23),
        constrained_layout=True
    )

    for ax, path in zip(axes.flat, snapshot_paths):
        img = plt.imread(path)
        ax.imshow(img)
        ax.axis("off")

    fig.savefig(
        out_dir / "evolution_15_panels.png",
        dpi=130
    )
    plt.close(fig)


def main():
    args = parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    dimensions = 2
    n_basis = 30
    n_stages = 5
    groups_per_stage = 3

    groups = make_input_groups(rng, n=15)
    centers = make_basis_centers(rng, n=n_basis)

    neuron = EnergyNeuron2D(
        centers=centers,
        sigma=args.sigma,
        eta=args.eta,
        decay=args.decay,
        kappa=args.kappa
    )

    axis = np.linspace(-2.3, 2.3, args.grid_size)
    X, Y = np.meshgrid(axis, axis)

    np.save(out_dir / "input_groups.npy", groups)
    np.save(out_dir / "basis_centers.npy", centers)

    records = []
    snapshot_paths = []
    snapshot_index = 0

    # Exactly 3 snapshots per stage
    snapshot_steps = sorted(set([
        max(1, args.steps_per_stage // 3),
        max(1, 2 * args.steps_per_stage // 3),
        args.steps_per_stage
    ]))

    if len(snapshot_steps) != 3:
        raise ValueError(
            "steps-per-stage must allow 3 distinct snapshots."
        )

    for stage in range(1, n_stages + 1):
        active_groups = stage * groups_per_stage

        print(
            f"\nStage {stage}/{n_stages}: "
            f"{active_groups} active groups"
        )

        for local_step in range(1, args.steps_per_stage + 1):
            global_step = (
                    (stage - 1) * args.steps_per_stage
                    + local_step
            )

            # Previously introduced groups remain active.
            group_index = rng.integers(active_groups)

            u = (
                    groups[group_index]
                    + rng.normal(0, args.noise, size=dimensions)
            )

            neuron.learn(u)

            if local_step in snapshot_steps:
                snapshot_index += 1

                record = save_snapshot(
                    neuron=neuron,
                    groups=groups,
                    active_groups=active_groups,
                    X=X,
                    Y=Y,
                    stage=stage,
                    step_in_stage=local_step,
                    global_step=global_step,
                    snapshot_index=snapshot_index,
                    out_dir=out_dir
                )

                records.append(record)
                snapshot_paths.append(
                    out_dir / record["filename"]
                )

                print(
                    f"  Step {global_step:5d} | "
                    f"Detected minima: "
                    f"{record['detected_minima']:2d}"
                )

        np.savez(
            out_dir / f"stage_{stage}_state.npz",
            weights=neuron.weights,
            centers=neuron.centers,
            groups=groups,
            active_groups=active_groups
        )

    # Save numerical summary
    with open(
            out_dir / "summary.csv",
            "w",
            newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=records[0].keys()
        )
        writer.writeheader()
        writer.writerows(records)

    save_evolution_grid(snapshot_paths, out_dir)

    print("\nCompleted.")
    print("Dimension:", dimensions)
    print("Gaussian basis functions:", n_basis)
    print("Input groups:", [3, 6, 9, 12, 15])
    print("Total steps:", n_stages * args.steps_per_stage)
    print("Snapshots:", len(records))
    print("Results:", out_dir.resolve())


if __name__ == "__main__":
    main()
