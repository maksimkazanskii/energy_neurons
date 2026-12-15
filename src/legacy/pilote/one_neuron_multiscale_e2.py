#!/usr/bin/env python3
"""E2: interleaved heterogeneous Gaussian noise scales for one energy neuron.

Online adaptive Gaussian centers with Hebbian learning.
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
                 allocation_threshold=None):
        self.c = np.empty((0, centers.shape[1]), dtype=float)
        self.d = centers.shape[1]
        self.w = np.zeros(0, dtype=float)
        self.sigma, self.kappa, self.gamma = sigma, kappa, gamma
        self.eta, self.decay = eta, decay
        self.novelty_threshold = novelty_threshold
        self.max_basis = max_basis
        self.initial_weight = initial_weight
        self.allocations = 0
        self.allocation_threshold = (novelty_threshold * sigma if allocation_threshold is None
                                     else allocation_threshold)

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

    def update(self, u, rho, allocation_threshold=None):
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



SCALE_NAMES = ('0.02', '0.04', '0.06', '0.10', '0.15')


def noise_sample(rng, family, d):
    return rng.standard_normal(d)


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def experiment(args, seed, d, condition):
    prng = np.random.default_rng(np.random.SeedSequence([seed, d, 1001]))
    patterns = make_patterns(prng, args.memories, d, args.radius, args.min_separation)
    distances = cdist(patterns, patterns)
    np.fill_diagonal(distances, np.inf)
    spacing = float(np.median(distances.min(axis=1)))
    assignment_rng = np.random.default_rng(np.random.SeedSequence([seed, d, 1101]))
    scale_values = numbers(args.scales, float)
    scale_labels = [f'{v:.4g}' for v in scale_values]
    groups = np.repeat(np.arange(len(scale_values)), args.memories // len(scale_values))
    assignment_rng.shuffle(groups)
    # Identical memory centers and scale-group assignment in both conditions.
    memory_sds = np.array([scale_values[g] if condition == 'heterogeneous'
                           else args.control_sd for g in groups], dtype=float)
    sigma_raw = args.sigma * np.sqrt(d / args.sigma_reference_dim)
    sigma = min(sigma_raw, args.sigma_cap) if args.sigma_scaling == 'capped' else sigma_raw
    noise_factor_dim = min(1., np.sqrt(args.noise_reference_dim / d)) if args.noise_scaling == 'fixed-norm' else 1.
    memory_sds *= noise_factor_dim
    base_allocation_threshold = args.novelty_threshold * sigma
    def allocation_threshold_for(sd):
        if args.allocation_mode == 'noise-aware':
            return max(base_allocation_threshold, args.noise_factor * np.sqrt(2*d) * sd)
        return base_allocation_threshold
    # Per-pattern threshold avoids using the largest variance for every memory.
    allocation_threshold = base_allocation_threshold
    model = Neuron(np.empty((0, d)), sigma, args.kappa, args.input_pull,
                   args.eta, args.decay, args.novelty_threshold,
                   args.basis_count, args.initial_weight, allocation_threshold)
    # Exactly the same count per memory, interleaved throughout training.
    rng = np.random.default_rng(np.random.SeedSequence([seed, d, 3003]))
    order = np.repeat(np.arange(args.memories), args.steps_per_pattern)
    rng.shuffle(order)
    for t, idx in enumerate(order, 1):
        u = patterns[idx] + memory_sds[idx] * rng.standard_normal(d)
        model.update(u, args.rho, allocation_threshold_for(memory_sds[idx]))
        if args.verbose and t % max(1, len(order)//10) == 0:
            print(f'  {condition} seed={seed} d={d} step={t}/{len(order)} centers={len(model.c)}', flush=True)
    # Use original two-stage retrieval and validate stationary minima.
    clean = np.array([model.retrieve(p) for p in patterns])
    tol = args.merge_tol * spacing
    labels = np.full(args.memories, -1, dtype=int)
    unique = []
    for i, z in enumerate(clean):
        k = next((j for j, x in enumerate(unique) if np.linalg.norm(z-x) < tol), None)
        if k is None:
            k = len(unique)
            unique.append(z)
        labels[i] = k
    counts = np.bincount(labels, minlength=len(unique))
    exclusive = counts[labels] == 1
    stable = np.zeros(args.memories, dtype=bool)
    gradients, curvatures = [], []
    for i, z in enumerate(clean):
        grad = float(np.linalg.norm(model.energy_grad(z)[1]))
        curvature = min_curvature(model, z)
        gradients.append(grad)
        curvatures.append(curvature)
        stable[i] = grad < args.grad_tol and curvature > args.curvature_tol
    # Approximate basis assignment for diagnostics, not an allocation label.
    assigned = np.bincount(cdist(model.c, patterns).argmin(axis=1), minlength=args.memories) if len(model.c) else np.zeros(args.memories, dtype=int)
    rows, confusions = [], []
    for i, p in enumerate(patterns):
        for cue_type in ('matched', 'control'):
            eval_rng = np.random.default_rng(np.random.SeedSequence([seed, d, i, 4004 if cue_type == 'matched' else 5005]))
            hit, classified, shifts = 0, 0, []
            wrong = {}
            for _ in range(args.trials):
                cue_sd = memory_sds[i] if cue_type == 'matched' else args.control_sd * noise_factor_dim
                cue = p + cue_sd * args.cue_multiplier * eval_rng.standard_normal(d)
                z = model.retrieve(cue)
                shift = float(np.linalg.norm(z-clean[i]))
                shifts.append(shift)
                pred = int(np.argmin(np.linalg.norm(patterns-z, axis=1)))
                classified += pred == i
                hit += bool(exclusive[i] and stable[i] and shift < 2*tol)
                if pred != i:
                    wrong[pred] = wrong.get(pred, 0) + 1
            for pred, count in wrong.items():
                confusions.append(dict(seed=seed, dimension=d, condition=condition,
                    true_memory=i, true_scale=scale_labels[groups[i]], predicted_memory=pred,
                    predicted_scale=scale_labels[groups[pred]], cue_type=cue_type, count=count))
            rows.append(dict(seed=seed, dimension=d, condition=condition, memory=i,
                scale=scale_labels[groups[i]], cue_type=cue_type, exclusive=int(exclusive[i]),
                stable=int(stable[i]), valid_attractor=int(exclusive[i] and stable[i]),
                retrieval=hit/args.trials, classification=classified/args.trials,
                mean_endpoint_shift=float(np.mean(shifts)),
                attractor_displacement=float(np.linalg.norm(clean[i]-p)),
                nearest_pattern_distance=float(distances[i].min()),
                gradient_norm=gradients[i], min_curvature=curvatures[i],
                assigned_centers=int(assigned[i]), total_centers=len(model.c),
                center_budget_exhausted=int(len(model.c) >= args.basis_count),
                sigma=sigma, noise_sd=memory_sds[i], cue_noise_sd=(memory_sds[i] if cue_type == 'matched' else args.control_sd * noise_factor_dim),
                 allocation_threshold=allocation_threshold_for(memory_sds[i])))
    run = dict(seed=seed, dimension=d, condition=condition, memories=args.memories,
               exclusive=int(exclusive.sum()), stable=int(stable.sum()),
               valid=int(np.sum(exclusive & stable)), distinct_endpoints=len(unique),
               centers=len(model.c), center_budget=args.basis_count,
               sigma=sigma, noise_sd_min=float(memory_sds.min()), noise_sd_max=float(memory_sds.max()),
               allocation_threshold_min=float(min(allocation_threshold_for(v) for v in memory_sds)),
               allocation_threshold_max=float(max(allocation_threshold_for(v) for v in memory_sds)),
               spacing=spacing)
    return rows, confusions, run


def aggregate(rows, keys):
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in keys)
        groups.setdefault(key, []).append(r)
    metrics = ('valid_attractor', 'exclusive', 'stable', 'retrieval', 'classification',
               'attractor_displacement', 'mean_endpoint_shift', 'assigned_centers',
               'gradient_norm', 'min_curvature')
    output = []
    for key, group in sorted(groups.items()):
        record = dict(zip(keys, key))
        record['n'] = len(group)
        record['n_seeds'] = len(set(r['seed'] for r in group))
        for metric in metrics:
            v = np.array([r[metric] for r in group], dtype=float)
            record[metric+'_mean'] = float(np.mean(v))
            record[metric+'_sd'] = float(np.std(v, ddof=1)) if len(v) > 1 else np.nan
        output.append(record)
    return output


def main():
    p = argparse.ArgumentParser(description='E2: interleaved heterogeneous Gaussian memory scales')
    p.add_argument('--dims', default='4,8,16,32,64,128,256')
    p.add_argument('--seeds', default='0,1,2,3,4')
    p.add_argument('--memories', type=int, default=50)
    p.add_argument('--steps-per-pattern', type=int, default=1600)
    p.add_argument('--trials', type=int, default=20)
    p.add_argument('--rhos', default='0.95', help='Single rho for E2')
    p.add_argument('--scales', default='0.02,0.04,0.06,0.10,0.15', help='Per-coordinate training noise SDs')
    p.add_argument('--control-sd', type=float, default=0.06)
    p.add_argument('--rho', type=float, default=None)
    p.add_argument('--radius', type=float, default=1.7)
    p.add_argument('--min-separation', type=float, default=.68)
    p.add_argument('--sigma', type=float, default=.20)
    p.add_argument('--sigma-reference-dim', type=float, default=2.)
    p.add_argument('--sigma-scaling', choices=('capped','sqrt'), default='capped')
    p.add_argument('--sigma-cap', type=float, default=.6)
    p.add_argument('--eta', type=float, default=.035)
    p.add_argument('--decay', type=float, default=0.)
    p.add_argument('--kappa', type=float, default=.12)
    p.add_argument('--input-pull', type=float, default=1.2)
    p.add_argument('--input-noise', type=float, default=.06)
    p.add_argument('--noise-scaling', choices=('fixed','fixed-norm'), default='fixed-norm')
    p.add_argument('--noise-reference-dim', type=float, default=256.)
    p.add_argument('--basis-count', type=int, default=361)
    p.add_argument('--novelty-threshold', type=float, default=1.5)
    p.add_argument('--initial-weight', type=float, default=.05)
    p.add_argument('--allocation-mode', choices=('original','noise-aware'), default='noise-aware')
    p.add_argument('--noise-factor', type=float, default=1.5)
    p.add_argument('--merge-tol', type=float, default=.08)
    p.add_argument('--grad-tol', type=float, default=1e-4)
    p.add_argument('--curvature-tol', type=float, default=1e-6)
    p.add_argument('--cue-multiplier', type=float, default=1.)
    p.add_argument('--no-control', action='store_true')
    p.add_argument('--verbose', action='store_true')
    p.add_argument('--out', default='results/gaussian_multiscale_e2')
    a = p.parse_args()
    if a.rho is None:
        rhos = numbers(a.rhos, float)
        if len(rhos) != 1:
            p.error('E2 accepts one rho at a time; use --rhos 0.95')
        a.rho = rhos[0]
    if not 0 <= a.rho <= 1 or a.memories < 5 or a.memories % 5 or a.trials < 1 or a.steps_per_pattern < 1:
        p.error('Require rho in [0,1], memories divisible by five, positive trials/steps')
    scales = numbers(a.scales, float)
    if len(scales) < 2 or any(x <= 0 for x in scales) or a.memories % len(scales) or a.control_sd <= 0:
        p.error('Require positive scales, positive control SD, and memories divisible by number of scales')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out/'config.json').write_text(json.dumps(vars(a), indent=2))
    all_rows, all_confusions, all_runs = [], [], []
    for seed in numbers(a.seeds, int):
        for d in numbers(a.dims, int):
            for condition in ('heterogeneous',) if a.no_control else ('heterogeneous', 'homogeneous_control'):
                try:
                    rows, confusions, run = experiment(a, seed, d, condition)
                except RuntimeError as e:
                    print(f'SKIP seed={seed} d={d} {condition}: {e}', flush=True)
                    continue
                all_rows.extend(rows)
                all_confusions.extend(confusions)
                all_runs.append(run)
                write_csv(out/'per_memory.csv', all_rows)
                write_csv(out/'confusions.csv', all_confusions)
                write_csv(out/'runs.csv', all_runs)
                write_csv(out/'by_scale.csv', aggregate(all_rows, ('dimension','condition','scale','cue_type')))
                write_csv(out/'overall.csv', aggregate(all_rows, ('dimension','condition','cue_type')))
                write_csv(out/'by_memory.csv', aggregate(all_rows, ('dimension','condition','memory','scale','cue_type')))
                print(f"seed={seed} d={d} {condition}: valid={run['valid']}/{a.memories} "
                      f"centers={run['centers']} threshold_range=[{run['allocation_threshold_min']:.3f},{run['allocation_threshold_max']:.3f}]", flush=True)
    seed_rows = []
    for (seed, d, condition, cue_type) in sorted(set((r['seed'],r['dimension'],r['condition'],r['cue_type']) for r in all_rows)):
        rr = [r for r in all_rows if (r['seed'],r['dimension'],r['condition'],r['cue_type']) == (seed,d,condition,cue_type)]
        seed_rows.append(dict(seed=seed, dimension=d, condition=condition, cue_type=cue_type,
                              retrieval=float(np.mean([r['retrieval'] for r in rr])),
                              classification=float(np.mean([r['classification'] for r in rr])),
                              valid_attractor=float(np.mean([r['valid_attractor'] for r in rr])),
                              exclusive=float(np.mean([r['exclusive'] for r in rr])),
                              stable=float(np.mean([r['stable'] for r in rr]))))
    write_csv(out/'seed_metrics.csv', seed_rows)
    print('Saved:', out.resolve(), flush=True)


if __name__ == '__main__':
    main()
