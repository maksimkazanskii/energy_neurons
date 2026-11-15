#!/usr/bin/env python3
"""Independent dimension x Gaussian-width sweep (five-seed default).

Run: python -u core/one_neuron_dimension_sigma_sweep.py

Keeps the original adaptive Gaussian energy, Hebbian rule, and retrieval metrics.
Each dimension uses the same patterns and noise stream across bandwidths.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


def numbers(s, typ):
    return [typ(x.strip()) for x in s.split(',') if x.strip()]


def sample_domain(rng, n, d, radius):
    if d == 1:
        return rng.uniform(-radius, radius, size=(n, 1))
    x = rng.normal(size=(n, d))
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-15)
    x *= radius * rng.random((n, 1)) ** (1.0 / d)
    return x


def make_patterns(rng, n, d, radius, min_separation):
    if d == 1:
        return np.linspace(-radius, radius, n)[:, None]
    points = []
    for _ in range(n):
        for attempt in range(100000):
            x = (rng.uniform(-radius, radius, size=d) if d == 2
                 else sample_domain(rng, 1, d, radius)[0])
            if all(np.linalg.norm(x - p) >= min_separation for p in points):
                points.append(x)
                break
        else:
            raise RuntimeError(
                f'Cannot place {n} patterns in d={d} with separation '
                f'{min_separation}; reduce --min-separation'
            )
    return np.asarray(points)


def make_basis(rng, d, radius, count):
    if d == 1:
        return np.linspace(-2.1, 2.1, count)[:, None]
    if d == 2 and count == 361:
        xx = np.linspace(-2.1, 2.1, 19)
        x, y = np.meshgrid(xx, xx, indexing='ij')
        return np.column_stack([x.ravel(), y.ravel()])
    return sample_domain(rng, count, d, radius)


class Neuron:
    """Online Gaussian allocation with the original energy and Hebbian rule."""

    def __init__(self, centers, sigma, kappa, gamma, eta, decay,
                 novelty_threshold=1.5, max_basis=361, initial_weight=0.05):
        self.c = np.empty((0, centers.shape[1]), dtype=float)
        self.d = centers.shape[1]
        self.w = np.zeros(0, dtype=float)
        self.sigma, self.kappa, self.gamma = sigma, kappa, gamma
        self.eta, self.decay = eta, decay
        self.novelty_threshold = novelty_threshold
        self.max_basis = max_basis
        self.initial_weight = initial_weight
        self.allocations = 0

    def phi(self, z):
        diff = self.c - z
        return np.exp(-np.sum(diff * diff, axis=1) / (2 * self.sigma ** 2))

    def energy_grad(self, z, cue=None):
        delta = z - self.c
        f = self.phi(z)
        wf = self.w * f
        e = .5 * self.kappa * np.dot(z, z) - np.sum(wf)
        g = self.kappa * z + (wf @ delta) / self.sigma ** 2
        if cue is not None:
            q = z - cue
            e += .5 * self.gamma * np.dot(q, q)
            g += self.gamma * q
        return float(e), g

    def hessian(self, z):
        delta = z - self.c
        wf = self.w * self.phi(z)
        return ((self.kappa + np.sum(wf) / self.sigma ** 2) * np.eye(self.d)
                - (delta.T * wf) @ delta / self.sigma ** 4)

    def relax(self, start, cue=None, maxiter=65):
        r = minimize(lambda x: self.energy_grad(x, cue),
                     np.asarray(start, dtype=float), jac=True,
                     method='L-BFGS-B', bounds=[(-2.3, 2.3)] * self.d,
                     options={'maxiter': maxiter, 'ftol': 1e-11, 'gtol': 1e-8})
        return r.x

    def update(self, u, rho):
        if len(self.c) == 0 or (len(self.c) < self.max_basis and
                                np.min(np.linalg.norm(self.c - u, axis=1)) >
                                self.novelty_threshold * self.sigma):
            self.c = np.vstack((self.c, np.asarray(u)[None, :]))
            self.w = np.append(self.w, self.initial_weight)
            self.allocations += 1
        z = self.relax(u, u)
        pre, post = self.phi(u), self.phi(z)
        self.w *= 1 - self.decay
        self.w += self.eta * pre * ((1 - rho) * post + rho * pre)

    def retrieve(self, cue):
        z = self.relax(cue, cue)
        return self.relax(z)


def min_curvature(model, z):
    """Smallest Hessian eigenvalue via the low-rank Gram matrix."""
    delta = z - model.c
    wf = model.w * model.phi(z)
    a0 = model.kappa + np.sum(wf) / model.sigma ** 2
    b = delta * np.sqrt(np.maximum(wf, 0))[:, None] / model.sigma ** 2
    return float(a0 - np.linalg.eigvalsh(b.T @ b)[-1]) if len(b) else float(a0)


def find_minima(model, patterns, centers, clean, rng, extra_starts, tolerance):
    starts = np.concatenate([
        patterns, centers, clean,
        sample_domain(rng, extra_starts, model.d,
                      max(np.linalg.norm(patterns, axis=1).max(), 1e-5))
    ])
    minima = []
    for x in starts:
        z = model.relax(x)
        _, g = model.energy_grad(z)
        if np.linalg.norm(g) > 1e-4 or min_curvature(model, z) <= 1e-6:
            continue
        if not any(np.linalg.norm(z - p) < tolerance for p in minima):
            minima.append(z)
    return np.array(minima).reshape(-1, model.d)


def energy_barriers(model, minima, n_neighbors, path_images, path_iters):
    """Approximate upper bounds on escape barriers from optimized paths."""
    m = len(minima)
    if m < 2:
        return np.nan
    distances = cdist(minima, minima)
    np.fill_diagonal(distances, np.inf)
    values = []

    for i in range(m):
        ei = model.energy_grad(minima[i])[0]
        best = np.inf
        for j in np.argsort(distances[i])[:min(n_neighbors, m - 1)]:
            a, b = minima[i], minima[j]
            t = np.linspace(0, 1, path_images + 2)[:, None]
            line = a + t * (b - a)
            original_peak = max(model.energy_grad(x)[0] for x in line)

            if path_iters <= 0:
                peak = original_peak
            else:
                scale = max(abs(original_peak - ei),
                            abs(model.energy_grad(b)[0] - ei), 1e-3)
                beta = 8.0 / scale
                spring = .05 * scale / max(np.sum((b - a) ** 2), 1e-6)
                shape = (path_images, model.d)

                def objective(flat):
                    path = np.concatenate(
                        [a[None], flat.reshape(shape), b[None]], axis=0
                    )
                    eg = [model.energy_grad(x) for x in path]
                    es = np.array([v[0] for v in eg])
                    grads = np.array([v[1] for v in eg])
                    shifted = beta * (es - np.max(es))
                    probs = np.exp(shifted)
                    probs /= probs.sum()
                    softmax = np.max(es) + np.log(np.exp(shifted).sum()) / beta
                    diffs = path[1:] - path[:-1]
                    penalty = spring * np.sum(diffs ** 2)
                    gg = probs[1:-1, None] * grads[1:-1]
                    gg += 2 * spring * (
                            2 * path[1:-1] - path[:-2] - path[2:]
                    )
                    return float(softmax + penalty), gg.ravel()

                result = minimize(
                    objective, line[1:-1].ravel(), jac=True,
                    method='L-BFGS-B', options={'maxiter': path_iters}
                )
                optimized = np.concatenate([
                    a[None], result.x.reshape(shape), b[None]
                ])
                peak = min(
                    original_peak,
                    max(model.energy_grad(x)[0] for x in optimized)
                )

            best = min(best, max(0., peak - ei))
        values.append(best)
    return float(np.median(values))


def evaluate(model, patterns, rng, args, spacing):
    clean = np.array([model.retrieve(p) for p in patterns])
    minima = find_minima(
        model, patterns, model.c, clean, rng,
        args.extra_starts, args.merge_tol * spacing
    )

    if not len(minima):
        return dict(
            attractor_count=0, assigned_attractors=0,
            exclusive_memories=0, exclusive_memory_fraction=0.,
            retrieval_accuracy=0., conditional_recovery=np.nan,
            epsilon_50=np.nan, median_energy_barrier=np.nan,
            min_hessian_eigenvalue=np.nan
        )

    labels = cdist(clean, minima).argmin(axis=1)
    mismatch = (np.linalg.norm(clean - minima[labels], axis=1) >
                args.merge_tol * spacing * 2)
    labels[mismatch] = -1
    counts = np.bincount(labels[labels >= 0], minlength=len(minima))
    exclusive = np.array([k >= 0 and counts[k] == 1 for k in labels])

    noise_levels = numbers(args.noise_levels, float)
    accuracies, conditional = [], []
    for eps in noise_levels:
        hit = 0
        for i, p in enumerate(patterns):
            if not exclusive[i]:
                continue
            for _ in range(args.trials):
                noise = rng.normal(size=model.d)
                noise /= max(np.linalg.norm(noise), 1e-12)
                end = model.retrieve(p + eps * spacing * noise)
                hit += int(
                    np.linalg.norm(end - minima[labels[i]]) <
                    args.merge_tol * spacing * 2
                )
        accuracies.append(hit / (len(patterns) * args.trials))
        conditional.append(
            hit / (int(exclusive.sum()) * args.trials)
            if exclusive.any() else np.nan
        )

    epsilon_50 = np.nan
    if exclusive.any():
        for k in range(1, len(noise_levels)):
            if conditional[k] <= .5 < conditional[k - 1]:
                x0, x1 = noise_levels[k - 1:k + 1]
                y0, y1 = conditional[k - 1:k + 1]
                epsilon_50 = x0 + (0.5 - y0) * (x1 - x0) / (y1 - y0)
                break

    barriers = (
        energy_barriers(model, minima, args.barrier_neighbors,
                        args.barrier_images, args.barrier_iters)
        if not args.skip_barriers else np.nan
    )
    curvature = min(min_curvature(model, x) for x in minima)

    return dict(
        attractor_count=len(minima),
        assigned_attractors=len(set(labels) - {-1}),
        exclusive_memories=int(exclusive.sum()),
        exclusive_memory_fraction=float(exclusive.mean()),
        retrieval_accuracy=accuracies[noise_levels.index(args.report_noise)],
        conditional_recovery=conditional[noise_levels.index(args.report_noise)],
        epsilon_50=epsilon_50,
        median_energy_barrier=barriers,
        min_hessian_eigenvalue=float(curvature)
    )




def append_row(path, row):
    exists = path.exists() and path.stat().st_size > 0
    with path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)



def summarize(rows, dims, memories, sigmas, output):
    metrics = ['attractor_count', 'assigned_attractors', 'exclusive_memories',
               'exclusive_memory_fraction', 'retrieval_accuracy',
               'conditional_recovery', 'epsilon_50', 'min_hessian_eigenvalue',
               'basis_count', 'allocations', 'basis_coverage_ratio', 'pattern_spacing']
    summary = []
    for n in memories:
        for d in dims:
            for sigma in sigmas:
                subset = [r for r in rows if int(r['memories']) == n
                          and int(r['dimension']) == d
                          and abs(float(r['sigma']) - sigma) < 1e-9]
                if not subset:
                    continue
                result = dict(memories=n, dimension=d, sigma=sigma,
                              n_seeds=len(subset))
                for k in metrics:
                    values = np.array([float(r[k]) for r in subset], dtype=float)
                    valid = values[np.isfinite(values)]
                    result[k + '_mean'] = float(valid.mean()) if len(valid) else np.nan
                    result[k + '_sd'] = (float(valid.std(ddof=1))
                                         if len(valid) > 1 else np.nan)
                    result[k + '_n_valid'] = len(valid)
                summary.append(result)
    if summary:
        tmp = output / 'summary.csv.tmp'
        with tmp.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        tmp.replace(output / 'summary.csv')
    return summary


def plot_heatmaps(summary, dims, memories, sigmas, out):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('Matplotlib missing; skipping heatmaps (pip install matplotlib)', flush=True)
        return
    from matplotlib.colors import Normalize
    metrics = [
        ('exclusive_memory_fraction', 'Exclusive memory fraction', 0., 1.),
        ('retrieval_accuracy', 'Overall retrieval accuracy', 0., 1.),
        ('conditional_recovery', 'Conditional recovery', 0., 1.),
        ('epsilon_50', 'Noise robustness ε50', None, None),
        ('basis_count', 'Allocated Gaussian centers', 0., None),
    ]
    lookup = {(int(r['memories']), int(r['dimension']), float(r['sigma'])): r
              for r in summary}
    plotdir = out / 'heatmaps'
    plotdir.mkdir(exist_ok=True)
    for metric, title, vmin, vmax in metrics:
        panels = []
        for n in memories:
            z = np.full((len(dims), len(sigmas)), np.nan)
            for i, d in enumerate(dims):
                for j, sigma in enumerate(sigmas):
                    r = lookup.get((n, d, sigma))
                    if r is not None:
                        z[i, j] = r[metric + '_mean']
            panels.append(z)
        finite = np.concatenate([z[np.isfinite(z)] for z in panels])
        if len(finite) == 0:
            continue
        if vmax is None:
            vmax = max(float(finite.max()), vmin if vmin is not None else 0.)
        if vmin is None:
            vmin = float(finite.min())
        if vmax <= vmin:
            vmax = vmin + 1e-6
        fig, axes = plt.subplots(1, len(memories), figsize=(4.0 * len(memories) + 1, 5),
                                 sharey=True, constrained_layout=True)
        axes = np.atleast_1d(axes)
        cmap = plt.get_cmap('viridis').copy()
        cmap.set_bad('#dddddd')
        for ax, n, z in zip(axes, memories, panels):
            im = ax.imshow(np.ma.masked_invalid(z), origin='lower', aspect='auto',
                           cmap=cmap, norm=Normalize(vmin=vmin, vmax=vmax))
            ax.set_title(f'N={n}')
            ax.set_xticks(range(len(sigmas)), [f'{s:g}' for s in sigmas], rotation=45)
            ax.set_yticks(range(len(dims)), [str(d) for d in dims])
            ax.set_xlabel('Gaussian bandwidth σ')
            if ax is axes[0]:
                ax.set_ylabel('Dimension d')
        fig.colorbar(im, ax=axes, label=title, shrink=.85)
        fig.suptitle(title)
        fig.savefig(plotdir / f'{metric}.png', dpi=180)
        fig.savefig(plotdir / f'{metric}.pdf')
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description='Fixed-sigma dimension × memory-load sweep')
    p.add_argument('--dims', default='2,4,8,16,32,64,128,256')
    p.add_argument('--memories', default='10,20,40,80',
                   help='Comma-separated memory loads, not a single integer')
    p.add_argument('--sigmas', default='0.10,0.20,0.30,0.40,0.60,0.80,1.00')
    p.add_argument('--seeds', default='0')
    p.add_argument('--rho', type=float, default=0.95)
    p.add_argument('--basis-count', type=int, default=361)
    p.add_argument('--novelty-threshold', type=float, default=1.5)
    p.add_argument('--initial-weight', type=float, default=0.05)
    p.add_argument('--steps-per-pattern', type=int, default=1600)
    p.add_argument('--radius', type=float, default=1.7)
    p.add_argument('--min-separation', type=float, default=0.25)
    p.add_argument('--eta', type=float, default=0.035)
    p.add_argument('--decay', type=float, default=0.0)
    p.add_argument('--kappa', type=float, default=0.12)
    p.add_argument('--input-pull', type=float, default=1.2)
    p.add_argument('--input-noise-norm', type=float, default=0.085)
    p.add_argument('--extra-starts', type=int, default=100)
    p.add_argument('--merge-tol', type=float, default=0.08)
    p.add_argument('--trials', type=int, default=10)
    p.add_argument('--noise-levels', default='0,0.05,0.1,0.2,0.3,0.5,0.75,1.0,1.5,2.0')
    p.add_argument('--report-noise', type=float, default=0.2)
    p.add_argument('--barrier-neighbors', type=int, default=3)
    p.add_argument('--barrier-images', type=int, default=12)
    p.add_argument('--barrier-iters', type=int, default=35)
    p.add_argument('--compute-barriers', action='store_true')
    p.add_argument('--no-plots', action='store_true')
    p.add_argument('--out', default='results/one_neuron_sigma_N')
    a = p.parse_args()
    dims = numbers(a.dims, int)
    memories = numbers(a.memories, int)
    sigmas = numbers(a.sigmas, float)
    seeds = numbers(a.seeds, int)
    if not dims or min(dims) < 2 or not memories or min(memories) < 2 or not sigmas or min(sigmas) <= 0 or not seeds:
        p.error('Require dimensions >= 2, memory loads >= 2, positive sigmas and seeds')
    if a.report_noise not in numbers(a.noise_levels, float):
        p.error('--report-noise must be included in --noise-levels')
    if not 0 <= a.rho <= 1 or a.basis_count < 1:
        p.error('Invalid rho or basis-count')
    a.skip_barriers = not a.compute_barriers
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    config_file = out / 'config.json'
    config = vars(a).copy()
    if config_file.exists():
        if json.loads(config_file.read_text()) != config:
            p.error('Output directory uses a different configuration; choose another --out')
    else:
        config_file.write_text(json.dumps(config, indent=2))
    results_file = out / 'all_results.csv'
    if results_file.exists():
        with results_file.open(newline='') as f:
            rows = list(csv.DictReader(f))
    else:
        rows = []
    done = {(int(r['seed']), int(r['dimension']), int(r['memories']),
             round(float(r['sigma']), 9)) for r in rows}
    total = len(seeds) * len(dims) * len(memories) * len(sigmas)
    print(f'Experiment: {total} runs; {len(done)} already completed', flush=True)
    for seed in seeds:
        for d in dims:
            for n in memories:
                if all((seed, d, n, round(s, 9)) in done for s in sigmas):
                    continue
                rng = np.random.default_rng(np.random.SeedSequence([seed, d, n, 1001]))
                try:
                    patterns = make_patterns(rng, n, d, a.radius, a.min_separation)
                except RuntimeError as exc:
                    raise RuntimeError(f'Cannot generate N={n}, d={d}: {exc}. '
                                       'Use a smaller --min-separation with a NEW --out.') from exc
                distances = cdist(patterns, patterns)
                np.fill_diagonal(distances, np.inf)
                spacing = float(np.median(distances.min(axis=1)))
                noise_sd = a.input_noise_norm / np.sqrt(d)
                train_rng = np.random.default_rng(np.random.SeedSequence([seed, d, n, 3003]))
                order = train_rng.integers(n, size=n * a.steps_per_pattern)
                noise = train_rng.normal(0, noise_sd, size=(len(order), d))
                for sigma in sigmas:
                    key = (seed, d, n, round(sigma, 9))
                    if key in done:
                        continue
                    model = Neuron(np.empty((0, d)), sigma, a.kappa, a.input_pull,
                                   a.eta, a.decay, a.novelty_threshold,
                                   a.basis_count, a.initial_weight)
                    print(f'RUN {len(done)+1}/{total}: seed={seed} d={d} N={n} '
                          f'sigma={sigma:g} noise_sd={noise_sd:.5g}', flush=True)
                    for t, ix in enumerate(order):
                        model.update(patterns[ix] + noise[t], a.rho)
                        if (t + 1) % max(1, len(order) // 4) == 0:
                            print(f'  training {t+1}/{len(order)}', flush=True)
                    ev_rng = np.random.default_rng(
                        np.random.SeedSequence([seed, d, n, 4004]))
                    metrics = evaluate(model, patterns, ev_rng, a, spacing)
                    learned_dist = cdist(patterns, model.c).min(axis=1)
                    row = dict(seed=seed, dimension=d, sigma=sigma, rho=a.rho,
                               memories=n, basis_count=len(model.c),
                               allocations=model.allocations, noise_sd=noise_sd,
                               noise_rms=a.input_noise_norm,
                               pattern_spacing=spacing,
                               basis_coverage_ratio=float(np.median(learned_dist) / sigma),
                               **metrics)
                    append_row(results_file, row)
                    rows.append(row)
                    done.add(key)
                    summary = summarize(rows, dims, memories, sigmas, out)
                    if not a.no_plots:
                        plot_heatmaps(summary, dims, memories, sigmas, out)
                    print(f'  exclusive={row["exclusive_memories"]}/{n} '
                          f'retrieval={row["retrieval_accuracy"]:.3f} '
                          f'centers={row["basis_count"]}', flush=True)
    print(f'Done. Outputs: {out.resolve()}', flush=True)


if __name__ == '__main__':
    main()
