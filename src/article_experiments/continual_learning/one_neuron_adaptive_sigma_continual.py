
#!/usr/bin/env python3
"""Replay-free continual learning with dimension-adaptive Gaussian energy neuron.

Online Gaussian centers with the base neuron Hebbian learning rule.
Training noise is capped below the reference dimension:
    tau(d) = input_noise * min(1, sqrt(noise_reference_dim / d))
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
                 novelty_threshold=1.5, max_basis=361, initial_weight=0.05,
                 noise_sd=0.0, allocation_mode='noise-aware', noise_factor=1.5):
        self.c = np.empty((0, centers.shape[1]), dtype=float)
        self.d = centers.shape[1]
        self.w = np.zeros(0, dtype=float)
        self.sigma, self.kappa, self.gamma = sigma, kappa, gamma
        self.eta, self.decay = eta, decay
        self.novelty_threshold = novelty_threshold
        self.max_basis = max_basis
        self.initial_weight = initial_weight
        self.allocations = 0
        self.noise_sd = noise_sd
        self.allocation_mode = allocation_mode
        self.noise_factor = noise_factor
        self.allocation_threshold = (
            max(self.novelty_threshold * self.sigma,
                self.noise_factor * np.sqrt(2 * self.d) * self.noise_sd)
            if self.allocation_mode == 'noise-aware'
            else self.novelty_threshold * self.sigma
        )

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
                                self.allocation_threshold):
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
    return float(a0 - np.linalg.eigvalsh(b @ b.T)[-1]) if len(b) else float(a0)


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


def _save_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _stable_minimum(model, start):
    z = model.relax(start)
    _, grad = model.energy_grad(z)
    stable = np.linalg.norm(grad) <= 1e-4 and min_curvature(model, z) > 1e-6
    return z, bool(stable)


def _evaluate_stage(model, patterns, stop, start, previous, spacing, args, rng):
    learned = patterns[:stop]
    tol = args.merge_tol * spacing
    clean = np.array([model.retrieve(p) for p in learned])
    previous_starts = (np.stack(list(previous.values())) if previous
                       else np.empty((0, model.d)))
    starts = np.concatenate((learned, model.c, clean, previous_starts,
                             sample_domain(rng, args.extra_starts, model.d,
                                           args.radius)))
    minima = []
    for x in starts:
        z, stable = _stable_minimum(model, x)
        if stable and not any(np.linalg.norm(z - v) < tol for v in minima):
            minima.append(z)
    minima = np.asarray(minima).reshape(-1, model.d)
    labels = np.full(stop, -1, dtype=int)
    if len(minima):
        ds = cdist(clean, minima)
        nearest = ds.argmin(axis=1)
        labels = np.where(ds[np.arange(stop), nearest] <= 2 * tol, nearest, -1)
    counts = np.bincount(labels[labels >= 0], minlength=len(minima))
    exclusive = np.array([j >= 0 and counts[j] == 1 for j in labels])

    # Diagnostic metrics only: no changes to training or retrieval decisions.
    levels = numbers(args.epsilon_levels, float)
    if sorted(levels) != levels or len(set(levels)) != len(levels):
        raise ValueError('--epsilon-levels must be sorted and unique')
    epsilon_hits = np.zeros((stop, len(levels)), dtype=float)

    # Independent RNG so diagnostics cannot alter the existing retrieval metric.
    diagnostic_rng = np.random.default_rng(np.random.SeedSequence(
        [args.diagnostic_seed, model.d, stop, int(round(model.sigma * 1e6))]))
    rows = []
    current = {}
    for i, pat in enumerate(learned):
        prior = previous.get(i)
        old_survived = np.nan
        drift = np.nan
        cue_retained = np.nan
        if prior is not None:
            candidate, stable = _stable_minimum(model, prior)
            drift = float(np.linalg.norm(candidate - prior))
            old_survived = int(stable and drift < args.retention_tolerance)
            cue_retained = int(bool(old_survived) and exclusive[i] and
                               np.linalg.norm(clean[i] - candidate) < 2 * tol)
        hits = 0
        for _ in range(args.trials):
            noise = rng.normal(size=model.d)
            noise /= max(np.linalg.norm(noise), 1e-12)
            end = model.retrieve(pat + args.report_noise * spacing * noise)
            if exclusive[i] and np.linalg.norm(end - minima[labels[i]]) < 2 * tol:
                hits += 1

        energy_pattern = model.energy_grad(pat)[0]
        energy_retrieved = model.energy_grad(clean[i])[0]
        energy_minimum = (model.energy_grad(minima[labels[i]])[0]
                          if labels[i] >= 0 else np.nan)
        for j, eps in enumerate(levels):
            if not exclusive[i]:
                continue
            for _ in range(args.epsilon_trials):
                noise = diagnostic_rng.normal(size=model.d)
                noise /= max(np.linalg.norm(noise), 1e-12)
                endpoint = model.retrieve(pat + eps * spacing * noise)
                epsilon_hits[i, j] += int(
                    np.linalg.norm(endpoint - minima[labels[i]]) < 2 * tol)
        rows.append(dict(
            group=i, learned_in_task=i // args.groups_per_task + 1,
            is_old=int(i < start), exclusive=int(exclusive[i]),
            retrieval=hits / args.trials,
            old_minimum_survived=old_survived, old_minimum_drift=drift,
            old_cue_retained=cue_retained,
            clean_attractor_xnorm=float(np.linalg.norm(clean[i])),
            energy_pattern=energy_pattern,
            energy_retrieved=energy_retrieved,
            energy_assigned_minimum=energy_minimum,
            energy_retrieval_drop=energy_pattern - energy_retrieved,
        ))
        current[i] = clean[i].copy()

    recovery = epsilon_hits.sum(axis=0) / (stop * args.epsilon_trials)
    conditional = (epsilon_hits.sum(axis=0) /
                   (int(exclusive.sum()) * args.epsilon_trials)
                   if exclusive.any() else np.full(len(levels), np.nan))
    epsilon50 = np.nan
    if exclusive.any():
        for j in range(1, len(levels)):
            if conditional[j] <= 0.5 < conditional[j-1]:
                if conditional[j] == conditional[j-1]:
                    epsilon50 = levels[j]
                else:
                    epsilon50 = levels[j-1] + (0.5 - conditional[j-1]) * (
                            levels[j] - levels[j-1]) / (conditional[j] - conditional[j-1])
                break

    # A missing crossing is reported as NaN, not an assumed epsilon50.
    barrier = (energy_barriers(model, minima, args.barrier_neighbors,
                               args.barrier_images, args.barrier_iters)
               if args.compute_barriers and len(minima) > 1 else np.nan)
    diagnostics = dict(
        epsilon_50=float(epsilon50),
        epsilon_max_tested=float(levels[-1]),
        recovery_at_epsilon_max=float(recovery[-1]),
        conditional_recovery_at_epsilon_max=float(conditional[-1]),
        median_energy_barrier=float(barrier),
        mean_energy_pattern=float(np.mean([r['energy_pattern'] for r in rows])),
        mean_energy_retrieved=float(np.mean([r['energy_retrieved'] for r in rows])),
        mean_energy_retrieval_drop=float(np.mean([r['energy_retrieval_drop'] for r in rows])),
        mean_energy_assigned_minimum=float(np.nanmean(
            [r['energy_assigned_minimum'] for r in rows]))
        if any(np.isfinite(r['energy_assigned_minimum']) for r in rows) else np.nan,
    )
    return rows, current, len(minima), diagnostics


def main():
    p = argparse.ArgumentParser(description='Replay-free sequential Gaussian-energy memory (adaptive sigma by default)')
    p.add_argument('--dims', default='4,8,16,32,64,128')
    p.add_argument('--rhos', default='0.95')
    p.add_argument('--seeds', default='0')
    p.add_argument('--tasks', type=int, default=10)
    p.add_argument('--groups-per-task', type=int, default=5)
    p.add_argument('--steps-per-pattern', type=int, default=1600)
    p.add_argument('--radius', type=float, default=1.7)
    p.add_argument('--min-separation', type=float, default=.68)
    p.add_argument('--basis-count', type=int, default=361)
    p.add_argument('--novelty-threshold', type=float, default=1.5)
    p.add_argument('--allocation-mode', choices=['original', 'noise-aware'],
                   default='noise-aware')
    p.add_argument('--noise-factor', type=float, default=1.5,
                   help='Multiplier on sqrt(2*d)*noise_sd for noise-aware allocation')
    p.add_argument('--initial-weight', type=float, default=.05)
    p.add_argument('--sigma', type=float, default=.2)
    p.add_argument('--sigma-reference-dim', type=float, default=2.)
    p.add_argument('--sigma-scaling', choices=['fixed', 'capped', 'sqrt'], default='capped')
    p.add_argument('--sigma-cap', type=float, default=.6)
    p.add_argument('--eta', type=float, default=.035)
    p.add_argument('--decay', type=float, default=0.)
    p.add_argument('--kappa', type=float, default=.12)
    p.add_argument('--input-pull', type=float, default=1.2)
    p.add_argument('--input-noise', type=float, default=.06)
    p.add_argument('--noise-scaling', choices=['fixed', 'fixed-norm'], default='fixed-norm')
    p.add_argument('--noise-reference-dim', type=float, default=256.)
    p.add_argument('--report-noise', type=float, default=.2)
    p.add_argument('--trials', type=int, default=10)
    p.add_argument('--merge-tol', type=float, default=.08)
    p.add_argument('--retention-tolerance', type=float, default=.25)
    p.add_argument('--extra-starts', type=int, default=100)
    p.add_argument('--epsilon-levels', default='0,0.2,0.5,1,2,4',
                   help='Noise amplitudes relative to pattern spacing for epsilon50')
    p.add_argument('--epsilon-trials', type=int, default=10)
    p.add_argument('--diagnostic-seed', type=int, default=99173)
    p.add_argument('--compute-barriers', action=argparse.BooleanOptionalAction, default=True,
                   help='Estimate straight-line or optimized energy barriers')
    p.add_argument('--barrier-neighbors', type=int, default=2)
    p.add_argument('--barrier-images', type=int, default=12)
    p.add_argument('--barrier-iters', type=int, default=0,
                   help='0=straight-line path; positive=optimize path')
    p.add_argument('--out', default='results/article/adaptive_sigma_continual')
    a = p.parse_args()
    dims, rhos, seeds = numbers(a.dims, int), numbers(a.rhos, float), numbers(a.seeds, int)
    if (not dims or min(dims) < 1 or not rhos or any(not 0 <= r <= 1 for r in rhos)
            or a.tasks < 1 or a.groups_per_task < 1 or a.steps_per_pattern < 1
            or a.sigma <= 0 or a.sigma_cap <= 0 or a.sigma_reference_dim <= 0
            or a.noise_reference_dim <= 0 or a.trials < 1 or a.noise_factor <= 0
            or a.epsilon_trials < 1 or a.barrier_neighbors < 1
            or a.barrier_images < 1 or a.barrier_iters < 0):
        p.error('Invalid experimental parameters')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(vars(a), indent=2))
    rows, stages, failures = [], [], []
    for seed in seeds:
        for d in dims:
            total = a.tasks * a.groups_per_task
            pattern_rng = np.random.default_rng(np.random.SeedSequence([seed, d, 1001]))
            try:
                patterns = make_patterns(pattern_rng, total, d, a.radius, a.min_separation)
            except RuntimeError as exc:
                failures.append(dict(seed=seed, dimension=d, reason=str(exc)))
                _save_csv(out / 'placement_failures.csv', failures)
                print(f'SKIP seed={seed} d={d}: {exc}', flush=True)
                continue
            sigma_raw = a.sigma * np.sqrt(d / a.sigma_reference_dim)
            sigma = (a.sigma if a.sigma_scaling == 'fixed' else
                     min(sigma_raw, a.sigma_cap) if a.sigma_scaling == 'capped'
                     else sigma_raw)
            noise_sd = (a.input_noise * min(1., np.sqrt(a.noise_reference_dim / d))
                        if a.noise_scaling == 'fixed-norm' else a.input_noise)
            for rho in rhos:
                model = Neuron(np.empty((0, d)), sigma, a.kappa, a.input_pull,
                               a.eta, a.decay, a.novelty_threshold,
                               a.basis_count, a.initial_weight,
                               noise_sd, a.allocation_mode, a.noise_factor)
                train_rng = np.random.default_rng(np.random.SeedSequence([seed, d, 3003]))
                eval_rng = np.random.default_rng(np.random.SeedSequence(
                    [seed, d, int(round(rho * 10000)), 4004]))
                previous = {}
                initial_retrieval = {}
                for task in range(1, a.tasks + 1):
                    start = (task - 1) * a.groups_per_task
                    stop = task * a.groups_per_task
                    steps = a.groups_per_task * a.steps_per_pattern
                    for step in range(steps):
                        idx = int(train_rng.integers(start, stop))
                        u = patterns[idx] + train_rng.normal(0, noise_sd, size=d)
                        model.update(u, rho)
                    learned = patterns[:stop]
                    if stop > 1:
                        dist = cdist(learned, learned)
                        np.fill_diagonal(dist, np.inf)
                        spacing = float(np.median(dist.min(axis=1)))
                    else:
                        spacing = 1.
                    memory_rows, previous, minima_count, diagnostics = _evaluate_stage(
                        model, patterns, stop, start, previous, spacing, a, eval_rng)
                    for r in memory_rows:
                        i = r['group']
                        if i not in initial_retrieval:
                            initial_retrieval[i] = r['retrieval']
                        r.update(seed=seed, dimension=d, rho=rho, task=task,
                                 sigma=sigma, noise_sd=noise_sd,
                                 pattern_spacing=spacing,
                                 retrieval_at_first_learning=initial_retrieval[i],
                                 retrieval_change=r['retrieval'] - initial_retrieval[i])
                    rows.extend(memory_rows)
                    old = [r for r in memory_rows if r['is_old']]
                    new = [r for r in memory_rows if not r['is_old']]
                    def mean(rs, key):
                        return float(np.mean([r[key] for r in rs])) if rs else np.nan
                    stage = dict(
                        seed=seed, dimension=d, rho=rho, task=task, memories=stop,
                        sigma=sigma, noise_sd=noise_sd, noise_rms=noise_sd * np.sqrt(d),
                        pattern_spacing=spacing, allocated_gaussians=len(model.c),
                        allocation_threshold=model.allocation_threshold,
                        allocation_mode=a.allocation_mode,
                        detected_minima=minima_count,
                        exclusive_total=sum(r['exclusive'] for r in memory_rows),
                        new_exclusive=sum(r['exclusive'] for r in new),
                        old_exclusive=sum(r['exclusive'] for r in old),
                        old_minima_survived=sum(r['old_minimum_survived'] for r in old),
                        old_cues_retained=sum(r['old_cue_retained'] for r in old),
                        new_retrieval=mean(new, 'retrieval'),
                        old_retrieval=mean(old, 'retrieval'),
                        total_retrieval=mean(memory_rows, 'retrieval'),
                        old_retrieval_change=mean(old, 'retrieval_change'),
                    )
                    stage.update(diagnostics)
                    stages.append(stage)
                    print(f'seed={seed} d={d} rho={rho:g} task={task} '
                          f'exclusive={stage["exclusive_total"]}/{stop} '
                          f'new={stage["new_retrieval"]:.3f} '
                          f'old={stage["old_retrieval"]:.3f} '
                          f'minima={minima_count} centers={len(model.c)} '
                          f'alloc_threshold={model.allocation_threshold:.3f}', flush=True)
                    _save_csv(out / 'per_memory.csv', rows)
                    _save_csv(out / 'stages.csv', stages)
    if stages:
        summary = []
        for d in sorted({r['dimension'] for r in stages}):
            for rho in rhos:
                for task in range(1, a.tasks + 1):
                    subset = [r for r in stages if r['dimension'] == d
                              and r['rho'] == rho and r['task'] == task]
                    if not subset:
                        continue
                    item = dict(dimension=d, rho=rho, task=task,
                                memories=task * a.groups_per_task, n_seeds=len(subset))
                    for key in ('total_retrieval', 'old_retrieval', 'new_retrieval',
                                'old_retrieval_change', 'exclusive_total',
                                'allocated_gaussians', 'detected_minima',
                                'old_minima_survived', 'epsilon_50',
                                'median_energy_barrier', 'mean_energy_pattern',
                                'mean_energy_retrieved', 'mean_energy_retrieval_drop',
                                'recovery_at_epsilon_max'):
                        values = np.asarray([r[key] for r in subset], dtype=float)
                        values = values[np.isfinite(values)]
                        item[key + '_mean'] = float(values.mean()) if len(values) else np.nan
                        item[key + '_sd'] = (float(values.std(ddof=1))
                                             if len(values) > 1 else np.nan)
                    summary.append(item)
        _save_csv(out / 'summary.csv', summary)
    print('Saved:', out.resolve(), flush=True)


if __name__ == '__main__':
    main()
