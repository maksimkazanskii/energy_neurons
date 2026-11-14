#!/usr/bin/env python3
"""Adaptive Gaussian neuron: rho x memory capacity, same plotting design.

Uses the supplied core module without modifying it. Each capacity is trained
from scratch, using nested targets and paired streams across rho values.
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.spatial.distance import cdist


def post_training_diagnostics(m, patterns, minima, labels, exclusive, a, rng):
    """Non-mutating diagnostics; barriers are straight-line upper-bound proxies."""
    spacing_dist = cdist(patterns, patterns)
    np.fill_diagonal(spacing_dist, np.inf)
    spacing = float(np.median(spacing_dist.min(axis=1)))
    levels = [float(v) for v in a.diagnostic_noises.split(",")]
    # Paired Gaussian noise across rho, but independent across levels/trials.
    perturbations = rng.normal(size=(len(levels), len(patterns), a.diagnostic_trials, 2))
    curve = []
    for j, eps in enumerate(levels):
        hits = 0
        for i, pattern in enumerate(patterns):
            if not exclusive[i]:
                continue
            for delta in perturbations[j, i]:
                z = m.retrieve(pattern + eps * spacing * delta)
                hits += int(np.linalg.norm(z - minima[labels[i]]) < 2 * a.merge_tol)
        curve.append(dict(noise=eps, retrieval_accuracy=hits / (len(patterns) * a.diagnostic_trials),
                          conditional_recovery=(hits / (int(exclusive.sum()) * a.diagnostic_trials)
                                                if exclusive.any() else float("nan"))))
    eps50 = float("nan")
    for before, after in zip(curve, curve[1:]):
        y0, y1 = before["conditional_recovery"], after["conditional_recovery"]
        if np.isfinite(y0) and np.isfinite(y1) and y0 >= .5 and y1 < .5:
            eps50 = before["noise"] + (.5 - y0) * (after["noise"] - before["noise"]) / (y1 - y0)
            break
    curvatures = [float(np.linalg.eigvalsh(m.hessian(z))[0]) for z in minima]
    barriers = []
    if len(minima) > 1:
        dist = cdist(minima, minima)
        np.fill_diagonal(dist, np.inf)
        for i, z in enumerate(minima):
            e0 = m.energy_grad(z)[0]
            candidate_barriers = []
            for j in np.argsort(dist[i])[:min(a.barrier_neighbors, len(minima)-1)]:
                path = z[None, :] + np.linspace(0, 1, a.barrier_samples)[:, None] * (minima[j] - z)[None, :]
                candidate_barriers.append(max(m.energy_grad(q)[0] for q in path) - e0)
            barriers.append(max(0., min(candidate_barriers)))
    return dict(spacing=spacing, epsilon_50=eps50,
                median_energy_barrier=float(np.median(barriers)) if barriers else float("nan"),
                min_hessian_eigenvalue=min(curvatures) if curvatures else float("nan"),
                median_hessian_eigenvalue=float(np.median(curvatures)) if curvatures else float("nan"),
                retrieval_at_0p2=next((v["retrieval_accuracy"] for v in curve if abs(v["noise"]-.2)<1e-9),float("nan")),
                conditional_at_0p2=next((v["conditional_recovery"] for v in curve if abs(v["noise"]-.2)<1e-9),float("nan"))), curve, curvatures, barriers



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='src/article_experiments/core/one_neuron_adaptive_gaussian.py')
    p.add_argument('--rhos', default='0,0.5,0.8,0.9,1')
    p.add_argument('--memories', default='5,10,20,40')
    p.add_argument('--steps-per-pattern', type=int, default=1600)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--basis-count', type=int, default=361)
    p.add_argument('--radius', type=float, default=1.7)
    p.add_argument('--min-separation', type=float, default=.48,
                   help='Minimum center separation; narrower sigma supports more distinct wells')
    p.add_argument('--sigma', type=float, default=.22,
                   help='Gaussian width; .22 increases overlap vs original .105')
    p.add_argument('--eta', type=float, default=.035)
    p.add_argument('--kappa', type=float, default=.025)
    p.add_argument('--input-pull', type=float, default=.12)
    p.add_argument('--input-noise', type=float, default=.02)
    p.add_argument('--decay', type=float, default=0.)
    p.add_argument('--novelty-threshold', type=float, default=1.5)
    p.add_argument('--initial-weight', type=float, default=.05)
    p.add_argument('--grid-size', type=int, default=200)
    p.add_argument('--cmap', default='viridis', help='Matplotlib colormap')
    p.add_argument('--color-mode', choices=['relative','absolute'], default='relative',
                   help='Relative: each panel E-max(E), shared contrast range; absolute: raw E')
    p.add_argument('--extra-starts', type=int, default=80)
    p.add_argument('--merge-tol', type=float, default=.08)
    p.add_argument('--retrieval-trials', type=int, default=10)
    p.add_argument('--retrieval-noise', type=float, default=.04)
    p.add_argument('--diagnostic-noises', default='0,0.05,0.1,0.2,0.3,0.5,0.75,1,1.5,2',
                   help='Gaussian per-coordinate SD as a fraction of median nearest-neighbor pattern spacing')
    p.add_argument('--diagnostic-trials', type=int, default=10)
    p.add_argument('--barrier-neighbors', type=int, default=3)
    p.add_argument('--barrier-samples', type=int, default=101)
    p.add_argument('--save-checkpoints', action='store_true')
    p.add_argument('--out', default='results/article/energy_neuron_capacity_rho')
    a = p.parse_args()
    rhos = [float(v) for v in a.rhos.split(',')]
    capacities = [int(v) for v in a.memories.split(',')]
    if not rhos or any(not 0 <= r <= 1 for r in rhos) or not capacities or any(n < 2 for n in capacities):
        p.error('Invalid rho or capacity list')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('energy_neuron_core', a.source)
    if spec is None or spec.loader is None:
        p.error(f'Cannot load source: {a.source}')
    core = importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
    pattern_rng = np.random.default_rng(np.random.SeedSequence([a.seed, 2, 1001]))
    all_patterns = core.make_patterns(pattern_rng, max(capacities), 2, a.radius, a.min_separation)
    basis = core.make_basis(np.random.default_rng(np.random.SeedSequence([a.seed, 2, 2002])),
                            2, a.radius, a.basis_count)
    x = np.linspace(-2.3, 2.3, a.grid_size)
    xx, yy = np.meshgrid(x, x)
    xy = np.column_stack((xx.ravel(), yy.ravel()))
    snapshots = {}
    records = []
    curve_records = []
    attractor_records = []
    if a.save_checkpoints:
        (out / "checkpoints").mkdir(exist_ok=True)
    for n in capacities:
        patterns = all_patterns[:n]
        total = n * a.steps_per_pattern
        train_rng = np.random.default_rng(np.random.SeedSequence([a.seed, n, 3003]))
        order = train_rng.integers(n, size=total)
        noise = train_rng.normal(0, a.input_noise, size=(total, 2))
        models = {rho: core.Neuron(basis, a.sigma, a.kappa, a.input_pull,
                                   a.eta, a.decay, a.novelty_threshold,
                                   a.basis_count, a.initial_weight) for rho in rhos}
        for t, idx in enumerate(order):
            u = patterns[idx] + noise[t]
            for rho, m in models.items():
                m.update(u, rho)
            if (t+1) % max(1, total//4) == 0:
                print(f'n={n} training {t+1}/{total}', flush=True)
        for rho, m in models.items():
            E = np.empty(len(xy))
            for j in range(0, len(xy), 1024):
                pts = xy[j:j+1024]
                delta = pts[:, None, :] - m.c[None, :, :]
                E[j:j+1024] = (.5*m.kappa*np.sum(pts*pts, axis=1)
                               - np.exp(-np.sum(delta*delta, axis=2)/(2*m.sigma**2)) @ m.w)
            clean = np.array([m.retrieve(pat) for pat in patterns])
            test_rng = np.random.default_rng(np.random.SeedSequence([a.seed, n, 4004]))
            starts = np.vstack((patterns, m.c, clean,
                                test_rng.uniform(-2, 2, (a.extra_starts, 2))))
            minima = []
            for start in starts:
                z = m.relax(start)
                _, grad = m.energy_grad(z)
                if np.linalg.norm(grad) > 1e-4 or np.linalg.eigvalsh(m.hessian(z))[0] <= 1e-6:
                    continue
                if all(np.linalg.norm(z-q) >= a.merge_tol for q in minima):
                    minima.append(z)
            minima = np.asarray(minima).reshape(-1, 2)
            if len(minima):
                labels = cdist(clean, minima).argmin(axis=1)
                good = np.linalg.norm(clean-minima[labels], axis=1) < 2*a.merge_tol
                counts = np.bincount(labels[good], minlength=len(minima))
                exclusive = good & (counts[labels] == 1)
            else:
                labels = np.full(n, -1); exclusive = np.zeros(n, dtype=bool)
            hits = 0
            # Same test noise across rho for each capacity and seed.
            eval_rng = np.random.default_rng(np.random.SeedSequence([a.seed, n, 5005]))
            eval_noise = eval_rng.normal(0, a.retrieval_noise, (n, a.retrieval_trials, 2))
            for i in range(n):
                if not exclusive[i]:
                    continue
                for perturb in eval_noise[i]:
                    z = m.retrieve(patterns[i] + perturb)
                    hits += int(np.linalg.norm(z - minima[labels[i]]) < 2*a.merge_tol)
            retrieval = hits / (n*a.retrieval_trials)
            # Diagnostics share the existing validated minima and exclusive assignments.
            diag_rng = np.random.default_rng(np.random.SeedSequence([a.seed, n, 6006]))
            diag, curve, curvatures, barriers = post_training_diagnostics(
                m, patterns, minima, labels, exclusive, a, diag_rng)
            for item in curve:
                curve_records.append(dict(seed=a.seed, sigma=a.sigma, rho=rho, memories=n, **item))
            for i, z in enumerate(minima):
                attractor_records.append(dict(seed=a.seed, sigma=a.sigma, rho=rho, memories=n,
                                              attractor=i, x=float(z[0]), y=float(z[1]),
                                              hessian_min_eigenvalue=curvatures[i],
                                              energy_barrier_proxy=barriers[i] if barriers else float('nan')))
            if a.save_checkpoints:
                np.savez_compressed(out / 'checkpoints' / f'model_n{n}_rho{rho:g}.npz',
                                    centers=m.c, weights=m.w, patterns=patterns, minima=minima,
                                    labels=labels, exclusive=exclusive, sigma=m.sigma, kappa=m.kappa,
                                    input_pull=a.input_pull, rho=rho, seed=a.seed)
            snapshots[(rho, n)] = (E.reshape(xx.shape), minima)
            records.append(dict(
                seed=a.seed,
                sigma=a.sigma,
                rho=rho,
                memories=n,
                minima=len(minima),
                exclusive_memories=int(exclusive.sum()),
                exclusive_fraction=float(exclusive.mean()),
                noisy_retrieval=retrieval,
                basis_count=len(m.c),
                allocations=m.allocations,
                **diag
            ))
            print(f'rho={rho:g} n={n} minima={len(minima)} '
                  f'exclusive={exclusive.sum()}/{n} retrieval={retrieval:.3f} '
                  f'basis={len(m.c)}', flush=True)
    with (out/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    for filename, data in [('noise_robustness.csv', curve_records),
                           ('attractor_details.csv', attractor_records)]:
        if data:
            with (out / filename).open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(data[0]))
                writer.writeheader(); writer.writerows(data)
    (out/'config.json').write_text(json.dumps(vars(a), indent=2))
    # Relative mode removes the large energy offset caused by memory count.
    # Use a shared contrast span to keep panels comparable without hiding wells.
    from matplotlib.colors import Normalize
    if a.color_mode == 'relative':
        surfaces = {key: E - E.max() for key, (E, _) in snapshots.items()}
        depths = np.array([-surface.min() for surface in surfaces.values()])
        contrast = float(np.percentile(depths, 90))
        if contrast <= 0:
            contrast = 1.0
        norm = Normalize(vmin=-contrast, vmax=0, clip=True)
        color_label = 'Relative energy E(z) − max(E) (clipped)'
    else:
        surfaces = {key: E for key, (E, _) in snapshots.items()}
        norm = Normalize(vmin=min(E.min() for E in surfaces.values()),
                         vmax=max(E.max() for E in surfaces.values()))
        color_label = 'Absolute uncued energy E(z)'
    fig, axs = plt.subplots(len(rhos), len(capacities),
                            figsize=(3.3*len(capacities)+1.0, 3.05*len(rhos)+.6),
                            sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=.075, right=.87, bottom=.095, top=.925,
                        wspace=.16, hspace=.34)
    for i, rho in enumerate(rhos):
        for j, n in enumerate(capacities):
            ax = axs[i, j]
            _, minima = snapshots[(rho, n)]
            ax.imshow(surfaces[(rho, n)], origin='lower',
                      extent=[x[0], x[-1], x[0], x[-1]],
                      cmap=a.cmap, norm=norm, interpolation='bilinear',
                      aspect='equal', rasterized=True)
            patterns = all_patterns[:n]
            ax.scatter(patterns[:, 0], patterns[:, 1], s=35, marker='x',
                       color='#ff5964', linewidths=1.4, zorder=5)
            if len(minima):
                ax.scatter(minima[:, 0], minima[:, 1], s=20,
                           facecolors='#58e1ff', edgecolors='#15263a',
                           linewidths=.55, zorder=6)
            ax.set_title(f'{n} memories | {len(minima)} minima', fontsize=10)
            ax.set_xlim(-2.3, 2.3); ax.set_ylim(-2.3, 2.3)
            ax.tick_params(labelsize=8, length=3)
            if j == 0:
                ax.set_ylabel(f'ρ = {rho:g}\ny', fontsize=10)
            if i == len(rhos)-1:
                ax.set_xlabel('x', fontsize=10)
    from matplotlib.cm import ScalarMappable
    sm = ScalarMappable(norm=norm, cmap=a.cmap)
    sm.set_array([])
    cax = fig.add_axes([.89, .20, .018, .64])
    fig.colorbar(sm, cax=cax, label=color_label)
    handles = [Line2D([0], [0], marker='x', linestyle='None', color='#ff5964',
                      markersize=7, label='Target memory'),
               Line2D([0], [0], marker='o', linestyle='None', color='#58e1ff',
                      markeredgecolor='#15263a', markersize=6,
                      label='Learned energy minimum')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.48, .012),
               ncol=2, frameon=False, fontsize=10)
    fig.suptitle(f'Energy neurons: attractor capacity under Hebbian mixing (σ = {a.sigma:g})',
                 fontsize=14)
    fig.savefig(out/'figure_rho_capacity.png', dpi=240, bbox_inches='tight')
    fig.savefig(out/'figure_rho_capacity.pdf', bbox_inches='tight')
    plt.close(fig)
    np.savez_compressed(out/'landscapes.npz', patterns=all_patterns, x=x,
                        rhos=np.array(rhos), memories=np.array(capacities),
                        **{f'energy_r{i}_n{n}':snapshots[(rho,n)][0]
                           for i,rho in enumerate(rhos) for n in capacities})
    print('Saved to', out.resolve(), flush=True)

if __name__ == '__main__':
    main()
