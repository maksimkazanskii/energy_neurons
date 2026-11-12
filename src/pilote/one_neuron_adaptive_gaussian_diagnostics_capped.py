
#!/usr/bin/env python3
"""Multidimensional Gaussian-energy neuron: 20 patterns, dimension x rho sweep.

Same energy and Hebbian mixture as one_neuron_no_replay_rho.py.
Stationary (interleaved) presentation of 20 patterns. Original-style regular
RBF basis for d=1,2; independent ball basis for d>2 with coverage-aware width.
No centers are placed deliberately at memories. Minima counts are lower bounds.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.linalg import eigh
from scipy.spatial.distance import cdist


def numbers(s, typ):
    return [typ(x.strip()) for x in s.split(',') if x.strip()]


def sample_domain(rng, n, d, radius):
    if d == 1:
        return rng.uniform(-radius, radius, size=(n, 1))
    x = rng.normal(size=(n, d))
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-15)
    # Uniform in d-dimensional ball; radius fixed across dimensions.
    x *= (radius * rng.random((n, 1)) ** (1.0 / d))
    return x


def make_patterns(rng, n, d, radius, min_separation):
    """Original-style separated input groups; d=1 uses evenly spaced points.

    No farthest-point optimization (which previously changed the geometry).
    """
    if d == 1:
        # 20 points cannot be 0.68 apart inside [-1.7,1.7].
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
    """Fixed basis independent of patterns, no seeded attractors.

    The d=2 default reproduces the old 19x19 grid over [-2.1,2.1].
    For d>2, a full tensor grid is infeasible; use independent samples.
    """
    if d == 1:
        return np.linspace(-2.1, 2.1, count)[:, None]
    if d == 2 and count == 361:
        xx = np.linspace(-2.1, 2.1, 19)
        x, y = np.meshgrid(xx, xx, indexing='ij')
        return np.column_stack([x.ravel(), y.ravel()])
    return sample_domain(rng, count, d, radius)


class Neuron:
    """Online Gaussian allocation, with the original energy and rho learning rule."""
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
        # Allocate only from incoming observations, never from ground-truth patterns.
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
        if np.linalg.norm(g) > 1e-4:
            continue
        if hessian_extrema(model, z)[0] <= 1e-6:
            continue
        if not any(np.linalg.norm(z - p) < tolerance for p in minima):
            minima.append(z)
    return np.array(minima).reshape(-1, model.d)


def energy_barriers(model, minima, n_neighbors, path_images, path_iters):
    """Optimized discrete paths, approximate UPPER BOUNDS on true escape barriers.

    Every path is optimized by minimizing a soft maximum of path energies,
    with a spring regularizer to avoid image collapse. Both the straight path
    and optimized path are checked; the lower maximum is reported. This is
    *not* a certified saddle calculation.
    """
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
                # Smooth maximum objective; rescale by characteristic energy.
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
    # Include clean retrieval endpoints in minima discovery, rather than
    # relying only on random multistart optimization.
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
    mismatch = (
            np.linalg.norm(clean - minima[labels], axis=1)
            > args.merge_tol * spacing * 2
    )
    labels[mismatch] = -1
    counts = np.bincount(
        labels[labels >= 0], minlength=len(minima)
    )
    exclusive = np.array([
        k >= 0 and counts[k] == 1 for k in labels
    ])

    noise_levels = numbers(args.noise_levels, float)
    accuracies = []
    conditional = []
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
                    np.linalg.norm(end - minima[labels[i]])
                    < args.merge_tol * spacing * 2
                )
        accuracies.append(hit / (len(patterns) * args.trials))
        conditional.append(
            hit / (int(exclusive.sum()) * args.trials)
            if exclusive.any() else np.nan
        )

    # Conditional epsilon50 is defined relative to uniquely stored patterns.
    epsilon_50 = np.nan
    if exclusive.any():
        for k in range(1, len(noise_levels)):
            if conditional[k] <= .5 < conditional[k-1]:
                x0, x1 = noise_levels[k-1:k+1]
                y0, y1 = conditional[k-1:k+1]
                epsilon_50 = x0 + (0.5 - y0) * (x1 - x0) / (y1 - y0)
                break

    barriers = (
        energy_barriers(
            model, minima, args.barrier_neighbors,
            args.barrier_images, args.barrier_iters
        ) if not args.skip_barriers else np.nan
    )
    curvature = min(
        hessian_extrema(model, x)[0] for x in minima
    )
    record = dict(
        attractor_count=len(minima),
        assigned_attractors=len(set(labels) - {-1}),
        exclusive_memories=int(exclusive.sum()),
        exclusive_memory_fraction=float(exclusive.mean()),
        retrieval_accuracy=accuracies[
            noise_levels.index(args.report_noise)
        ],
        conditional_recovery=conditional[
            noise_levels.index(args.report_noise)
        ],
        epsilon_50=epsilon_50,
        median_energy_barrier=barriers,
        min_hessian_eigenvalue=float(curvature)
    )
    return record



def hessian_extrema(model, z):
    """Eigenvalue extrema of H=a*I-B.T@B without constructing a d*d matrix."""
    delta = z - model.c
    wf = np.maximum(model.w * model.phi(z), 0.0)
    a = model.kappa + wf.sum() / model.sigma**2
    if not len(wf):
        return float(a), float(a)
    b = delta * np.sqrt(wf)[:, None] / model.sigma**2
    gram = b @ b.T
    largest = eigh(gram, subset_by_index=[len(wf)-1, len(wf)-1],
                   eigvals_only=True, check_finite=False)[0]
    return float(a-largest), float(a)


def diagnostic_snapshot(model, patterns, step, seed, d, rho, out):
    """Non-mutating diagnostics of the learned energy landscape."""
    n = len(model.c)
    spacing_matrix = cdist(patterns, patterns)
    np.fill_diagonal(spacing_matrix, np.inf)
    nn = spacing_matrix.min(axis=1)
    centers_nearest = cdist(patterns, model.c).min(axis=1) if n else np.full(len(patterns), np.nan)
    center_dist = cdist(model.c, model.c) if n > 1 else np.empty((0, 0))
    if n > 1:
        np.fill_diagonal(center_dist, np.inf)
        center_nn = center_dist.min(axis=1)
        cross_activation = np.exp(-center_dist**2/(2*model.sigma**2))
        np.fill_diagonal(cross_activation, 0)
    else:
        center_nn = np.array([np.nan])
        cross_activation = np.zeros((n,n))
    phi_at_patterns = np.array([model.phi(x) for x in patterns])
    weighted_phi = phi_at_patterns * model.w[None,:]
    own = phi_at_patterns.max(axis=1) if n else np.zeros(len(patterns))
    other = np.sort(phi_at_patterns, axis=1)[:,-2] if n > 1 else np.zeros(len(patterns))
    # Test whether clean pattern starts reach distinct autonomous minima.
    endpoints = np.array([model.relax(p) for p in patterns])
    unique = []
    for z in endpoints:
        if not any(np.linalg.norm(z-v)<0.08 for v in unique):
            unique.append(z)
    h_origin = hessian_extrema(model, np.zeros(d))
    h_end = np.array([hessian_extrema(model, z)[0] for z in endpoints])
    grad_at_patterns = np.array([np.linalg.norm(model.energy_grad(p)[1]) for p in patterns])
    row = dict(seed=seed,dimension=d,rho=rho,step=step,sigma=model.sigma,
               n_centers=n,n_unique_clean_endpoints=len(unique),
               allocation_fraction=float(n/model.max_basis),
               rms_training_noise=float(model.input_noise*np.sqrt(d)) if hasattr(model,'input_noise') else float('nan'),
               pattern_nn_median=float(np.median(nn)),
               center_nn_median=float(np.nanmedian(center_nn)),
               pattern_to_center_median=float(np.median(centers_nearest)),
               center_nn_over_sigma=float(np.nanmedian(center_nn)/model.sigma),
               cross_activation_max=float(cross_activation.max()) if n else 0.,
               cross_activation_mean_offdiag=float(cross_activation.sum()/max(n*(n-1),1)),
               phi_nearest_median=float(np.median(own)),
               phi_second_median=float(np.median(other)),
               weighted_phi_sum_median=float(np.median(weighted_phi.sum(axis=1))),
               weight_min=float(model.w.min()) if n else 0.,
               weight_median=float(np.median(model.w)) if n else 0.,
               weight_max=float(model.w.max()) if n else 0.,
               weight_sum=float(model.w.sum()),
               origin_hessian_min=float(h_origin[0]),
               origin_hessian_max=float(h_origin[-1]),
               endpoint_hessian_min=float(h_end.min()),
               endpoint_hessian_median=float(np.median(h_end)),
               pattern_gradient_median=float(np.median(grad_at_patterns)),
               endpoint_radius_median=float(np.median(np.linalg.norm(endpoints,axis=1))),
               endpoint_to_pattern_median=float(np.median(np.linalg.norm(endpoints-patterns,axis=1))))
    file = out/'diagnostics.csv'
    with file.open('a',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(row))
        if f.tell()==0: writer.writeheader()
        writer.writerow(row)
    print('DIAG seed={} d={} step={} centers={} endpoints={} '
          'w_med={:.3g} w_max={:.3g} nn/sigma={:.3g} '
          'cross_max={:.3g} origin_Hmin={:.3g} end_Hmin={:.3g} '
          'endpoint_shift={:.3g}'.format(seed,d,step,n,len(unique),
                                         row['weight_median'],row['weight_max'],row['center_nn_over_sigma'],
                                         row['cross_activation_max'],row['origin_hessian_min'],
                                         row['endpoint_hessian_min'],row['endpoint_to_pattern_median']),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dims', default='1,2,4,8,16')
    p.add_argument('--rhos', default='0.8,0.9,0.95,0.975,1.0')
    p.add_argument('--seeds', default='0,1,2,3,4')
    p.add_argument('--memories', type=int, default=20)
    p.add_argument('--basis-count', type=int, default=361, help='Maximum adaptive Gaussian components')
    p.add_argument('--novelty-threshold', type=float, default=1.5, help='Allocate when nearest center distance exceeds this multiple of sigma')
    p.add_argument('--initial-weight', type=float, default=0.05)
    p.add_argument('--steps-per-pattern', type=int, default=1600)
    p.add_argument('--radius', type=float, default=1.7)
    p.add_argument('--min-separation', type=float, default=.68)
    p.add_argument('--sigma', type=float, default=.20)
    p.add_argument('--sigma-cap', type=float, default=.6, help='Upper ceiling for sigma(d)')
    p.add_argument('--sigma-scaling', choices=['capped','sqrt'], default='capped')
    p.add_argument('--sigma-reference-dim', type=float, default=2.0,
                   help='Reference dimension for sqrt(d/reference_dim) bandwidth scaling')
    p.add_argument('--eta', type=float, default=.035)
    p.add_argument('--decay', type=float, default=0.)
    p.add_argument('--kappa', type=float, default=.12)
    p.add_argument('--input-pull', type=float, default=1.2)
    p.add_argument('--input-noise', type=float, default=.06,
                   help='Per-coordinate training noise at the reference dimension')
    p.add_argument('--noise-scaling', choices=['fixed','fixed-norm'], default='fixed-norm',
                   help='fixed-norm: input_noise * sqrt(noise_reference_dim/d); fixed: constant per-coordinate')
    p.add_argument('--noise-reference-dim', type=float, default=256.,
                   help='Reference dimension for fixed-norm training noise')
    p.add_argument('--extra-starts', type=int, default=100)
    p.add_argument('--merge-tol', type=float, default=.08,
                   help='Absolute tolerance for attractor matching')
    p.add_argument('--trials', type=int, default=10)
    p.add_argument(
        '--noise-levels',
        default='0,0.05,0.1,0.2,0.3,0.5,0.75,1.0,1.5,2.0'
    )
    p.add_argument('--report-noise', type=float, default=.2)
    p.add_argument('--barrier-neighbors', type=int, default=3)
    p.add_argument('--barrier-images', type=int, default=12)
    p.add_argument('--barrier-iters', type=int, default=35)
    p.add_argument('--skip-barriers', action='store_true')
    p.add_argument('--diagnostics', action='store_true', help='Record energy/geometry diagnostics at training checkpoints')
    p.add_argument('--out', default='results/one_neuron_multidimensional')
    a = p.parse_args()

    dims = numbers(a.dims, int)
    rhos = numbers(a.rhos, float)
    seeds = numbers(a.seeds, int)
    if not dims or min(dims) < 1 or not rhos or any(
            not 0 <= r <= 1 for r in rhos
    ):
        p.error('Dimensions must be positive and rho in [0,1]')
    if a.sigma <= 0 or a.sigma_reference_dim <= 0 or a.sigma_cap <= 0 or a.noise_reference_dim <= 0 or a.input_noise < 0:
        p.error('--sigma and --sigma-reference-dim must be positive')
    if a.report_noise not in numbers(a.noise_levels, float):
        p.error('--report-noise must appear in --noise-levels')

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(vars(a), indent=2))
    if a.diagnostics and (out / 'diagnostics.csv').exists():
        (out / 'diagnostics.csv').unlink()
    rows = []

    for seed in seeds:
        for d in dims:
            rng = np.random.default_rng(
                np.random.SeedSequence([seed, d, 1001])
            )
            patterns = make_patterns(
                rng, a.memories, d, a.radius, a.min_separation
            )
            basis = make_basis(
                np.random.default_rng(
                    np.random.SeedSequence([seed, d, 2002])
                ),
                d, a.radius, a.basis_count
            )

            dd = cdist(patterns, patterns)
            np.fill_diagonal(dd, np.inf)
            spacing = float(np.median(dd.min(axis=1)))
            basis_dist = cdist(patterns, basis).min(axis=1)
            sigma_raw = a.sigma * np.sqrt(d / a.sigma_reference_dim)
            sigma = min(sigma_raw, a.sigma_cap) if a.sigma_scaling == 'capped' else sigma_raw
            noise_sd = (a.input_noise * np.sqrt(a.noise_reference_dim / d)
                        if a.noise_scaling == 'fixed-norm' else a.input_noise)
            print(f'seed={seed} d={d} sigma={sigma:.5f} scaling={a.sigma_scaling} '
                  f'noise_sd={noise_sd:.6f} noise_rms={noise_sd*np.sqrt(d):.4f}', flush=True)
            coverage = float(np.median(basis_dist) / sigma)

            # Identical training samples and order for every rho.
            train_rng = np.random.default_rng(
                np.random.SeedSequence([seed, d, 3003])
            )
            order = train_rng.integers(
                a.memories, size=a.memories * a.steps_per_pattern
            )
            models = {
                rho: Neuron(
                    basis, sigma, a.kappa,
                    a.input_pull, a.eta, a.decay,
                    a.novelty_threshold, a.basis_count, a.initial_weight
                )
                for rho in rhos
            }

            for model in models.values():
                model.input_noise = noise_sd
            for t, ix in enumerate(order):
                u = patterns[ix] + train_rng.normal(0, noise_sd, size=d)
                for rho in rhos:
                    models[rho].update(u, rho)
                if a.diagnostics and (t + 1) % max(1, len(order) // 4) == 0:
                    for rho in rhos:
                        diagnostic_snapshot(models[rho], patterns, t+1, seed, d, rho, out)
                if (t + 1) % max(1, len(order) // 4) == 0:
                    print(
                        f'seed={seed} d={d} '
                        f'training {t+1}/{len(order)}',
                        flush=True
                    )

            for rho in rhos:
                ev_rng = np.random.default_rng(
                    np.random.SeedSequence([
                        seed, d, int(round(rho * 10000)), 4004
                    ])
                )
                metrics = evaluate(
                    models[rho], patterns, ev_rng, a, spacing
                )
                learned_dist = cdist(patterns, models[rho].c).min(axis=1)
                row = dict(
                    seed=seed, dimension=d, rho=rho,
                    memories=a.memories, basis_count=len(models[rho].c), allocations=models[rho].allocations,
                    sigma=sigma, input_noise_sd=noise_sd, noise_rms=noise_sd*np.sqrt(d), pattern_spacing=spacing,
                    basis_coverage_ratio=float(np.median(learned_dist) / sigma), **metrics
                )
                rows.append(row)
                print(
                    f'seed={seed} d={d} rho={rho:g} '
                    f'minima={row["attractor_count"]} '
                    f'exclusive={row["exclusive_memories"]}/{a.memories} '
                    f'retrieval={row["retrieval_accuracy"]:.3f} '
                    f'eps50={row["epsilon_50"]:.3g} '
                    f'barrier={row["median_energy_barrier"]:.3g}',
                    flush=True
                )
                with (out / 'all_results.csv').open(
                        'w', newline=''
                ) as f:
                    w = csv.DictWriter(f, fieldnames=list(row))
                    w.writeheader()
                    w.writerows(rows)

    keys = [
        'attractor_count',
        'exclusive_memory_fraction',
        'retrieval_accuracy',
        'epsilon_50',
        'median_energy_barrier',
        'min_hessian_eigenvalue',
        'basis_coverage_ratio', 'basis_count', 'allocations'
    ]
    summary = []
    for d in dims:
        for rho in rhos:
            selected = [
                r for r in rows
                if r['dimension'] == d and r['rho'] == rho
            ]
            result = dict(
                dimension=d, rho=rho, n_seeds=len(selected)
            )
            for k in keys:
                v = np.array(
                    [r[k] for r in selected], dtype=float
                )
                finite = v[np.isfinite(v)]
                result[k + '_mean'] = (
                    float(finite.mean()) if len(finite) else np.nan
                )
                result[k + '_sd'] = (
                    float(finite.std(ddof=1))
                    if len(finite) > 1 else np.nan
                )
                result[k + '_n_valid'] = len(finite)
            summary.append(result)

    with (out / 'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print('Saved:', out.resolve(), flush=True)


if __name__ == '__main__':
    main()