
#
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
    # Restart the entire sequential placement if early random choices block
    # later placements. Do not silently reduce the requested separation.
    for restart in range(100):
        points = []
        for _ in range(n):
            for attempt in range(10000):
                x = (rng.uniform(-radius, radius, size=d) if d == 2
                     else sample_domain(rng, 1, d, radius)[0])
                if all(np.linalg.norm(x - p) >= min_separation for p in points):
                    points.append(x)
                    break
            else:
                break
        if len(points) == n:
            return np.asarray(points)
    raise RuntimeError(
        f'Cannot place {n} patterns in d={d} with separation '
        f'{min_separation} after 100 full restarts; '
        'reduce --min-separation or increase --radius'
    )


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
        if np.linalg.eigvalsh(model.hessian(z))[0] <= 1e-6:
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
        np.linalg.eigvalsh(model.hessian(x))[0] for x in minima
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


def main():
    p = argparse.ArgumentParser(description='Replay-free continual adaptive Gaussian energy memory: 5,10,15,20,25')
    p.add_argument('--dims', default='2,4,8,16')
    p.add_argument('--rhos', default='0.95')
    p.add_argument('--seeds', default='0')
    p.add_argument('--tasks', type=int, default=5)
    p.add_argument('--groups-per-task', type=int, default=5)
    p.add_argument('--steps-per-task', type=int, default=8000)
    p.add_argument('--sigma', type=float, default=.2)
    p.add_argument('--sigma-reference-dim', type=float, default=2.)
    p.add_argument('--radius', type=float, default=1.7)
    p.add_argument('--min-separation', type=float, default=.68)
    p.add_argument('--basis-count', type=int, default=361)
    p.add_argument('--novelty-threshold', type=float, default=1.5)
    p.add_argument('--initial-weight', type=float, default=.05)
    p.add_argument('--eta', type=float, default=.035)
    p.add_argument('--decay', type=float, default=0.)
    p.add_argument('--kappa', type=float, default=.12)
    p.add_argument('--input-pull', type=float, default=1.2)
    p.add_argument('--input-noise', type=float, default=.06)
    p.add_argument('--report-noise', type=float, default=.2, help='Noise magnitude as fraction of median nearest pattern spacing')
    p.add_argument('--trials', type=int, default=10)
    p.add_argument('--merge-tol', type=float, default=.08, help='Attractor matching tolerance as fraction of pattern spacing')
    p.add_argument('--retention-tolerance', type=float, default=.25, help='Maximum absolute displacement for old minimum identity')
    p.add_argument('--extra-starts', type=int, default=100)
    p.add_argument('--out', default='results/adaptive_no_replay')
    a = p.parse_args()
    if min(numbers(a.dims,int)) < 1 or a.tasks < 1 or a.groups_per_task < 1 or a.sigma <= 0 or a.sigma_reference_dim <= 0:
        p.error('Invalid dimensions, tasks, groups or sigma')
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps(vars(a),indent=2))
    rows=[]; stages=[]
    for seed in numbers(a.seeds,int):
        for d in numbers(a.dims,int):
            rng=np.random.default_rng(np.random.SeedSequence([seed,d,1001]))
            total=a.tasks*a.groups_per_task
            patterns=make_patterns(rng,total,d,a.radius,a.min_separation)
            sigma=a.sigma*np.sqrt(d/a.sigma_reference_dim)
            # The original adaptive Neuron ignores the provided basis positions;
            # pass a shape-only placeholder to preserve its implementation.
            basis=np.empty((0,d))
            for rho in numbers(a.rhos,float):
                model=Neuron(basis,sigma,a.kappa,a.input_pull,a.eta,a.decay,
                             a.novelty_threshold,a.basis_count,a.initial_weight)
                train_rng=np.random.default_rng(np.random.SeedSequence([seed,d,3003]))
                eval_rng=np.random.default_rng(np.random.SeedSequence([seed,d,int(round(rho*10000)),4004]))
                previous={}  # original pattern index -> previous clean minimum (identity tracking)
                for task in range(1,a.tasks+1):
                    start=(task-1)*a.groups_per_task; stop=task*a.groups_per_task
                    for step in range(a.steps_per_task):
                        ix=int(train_rng.integers(start,stop))  # ONLY current five; NO REPLAY
                        u=patterns[ix]+train_rng.normal(0,a.input_noise,d)
                        model.update(u,rho)
                    learned=patterns[:stop]
                    distances=cdist(learned,learned)
                    np.fill_diagonal(distances,np.inf)
                    spacing=float(np.median(distances.min(axis=1))) if stop>1 else 1.
                    tol=a.merge_tol*spacing
                    clean=np.array([model.retrieve(pat) for pat in learned])
                    # Find stable autonomous minima, including the prior minima as starts.
                    starts=np.concatenate([learned,model.c,clean,
                                           np.array(list(previous.values())).reshape(-1,d),
                                           sample_domain(eval_rng,a.extra_starts,d,a.radius)])
                    minima=[]
                    for x in starts:
                        z=model.relax(x)
                        _,grad=model.energy_grad(z)
                        if np.linalg.norm(grad)>1e-4 or np.linalg.eigvalsh(model.hessian(z))[0]<=1e-6:
                            continue
                        if not any(np.linalg.norm(z-m)<tol for m in minima):
                            minima.append(z)
                    minima=np.asarray(minima).reshape(-1,d)
                    labels=np.full(stop,-1,dtype=int)
                    if len(minima):
                        dist=cdist(clean,minima)
                        nearest=dist.argmin(axis=1)
                        labels=np.where(dist[np.arange(stop),nearest] <= 2*tol,nearest,-1)
                    counts=np.bincount(labels[labels>=0],minlength=len(minima))
                    exclusive=np.array([lab>=0 and counts[lab]==1 for lab in labels])
                    current={}
                    for i,pat in enumerate(learned):
                        is_old=i<start
                        old=previous.get(i)
                        # Check existence of old minimum independently of cue retrieval:
                        # relaxation from its prior position, with positive Hessian and low gradient.
                        old_survived=False; drift=np.nan
                        if old is not None:
                            candidate=model.relax(old)
                            _,grad=model.energy_grad(candidate)
                            stable=(np.linalg.norm(grad)<=1e-4 and
                                    np.linalg.eigvalsh(model.hessian(candidate))[0]>1e-6)
                            drift=float(np.linalg.norm(candidate-old))
                            old_survived=bool(stable and drift<a.retention_tolerance)
                        hits=0
                        for _ in range(a.trials):
                            direction=eval_rng.normal(size=d)
                            direction/=max(np.linalg.norm(direction),1e-12)
                            dest=model.retrieve(pat+a.report_noise*spacing*direction)
                            if exclusive[i] and np.linalg.norm(dest-minima[labels[i]])<2*tol:
                                hits+=1
                        row=dict(seed=seed,dimension=d,rho=rho,task=task,group=i,
                                 learned_in_task=i//a.groups_per_task+1,is_old=int(is_old),
                                 sigma=sigma,pattern_spacing=spacing,
                                 exclusive=int(exclusive[i]),retrieval=hits/a.trials,
                                 old_minimum_survived=int(old_survived) if old is not None else np.nan,
                                 old_minimum_drift=drift,
                                 old_cue_retained=int(old_survived and exclusive[i] and
                                                      np.linalg.norm(clean[i]-old)<a.retention_tolerance)
                                 if old is not None else np.nan,
                                 minimum=clean[i].tolist())
                        rows.append(row)
                        current[i]=clean[i].copy()
                    previous=current
                    group_rows=rows[-stop:]
                    old_rows=[r for r in group_rows if r['is_old']]
                    new_rows=[r for r in group_rows if not r['is_old']]
                    summary=dict(seed=seed,dimension=d,rho=rho,task=task,memories=stop,
                                 sigma=sigma,allocated_gaussians=len(model.c),
                                 detected_minima=len(minima),
                                 exclusive_total=sum(r['exclusive'] for r in group_rows),
                                 new_exclusive=sum(r['exclusive'] for r in new_rows),
                                 old_exclusive=sum(r['exclusive'] for r in old_rows),
                                 old_minima_survived=sum(r['old_minimum_survived'] for r in old_rows),
                                 old_cues_retained=sum(r['old_cue_retained'] for r in old_rows),
                                 new_retrieval=float(np.mean([r['retrieval'] for r in new_rows])),
                                 old_retrieval=float(np.mean([r['retrieval'] for r in old_rows])) if old_rows else np.nan,
                                 total_retrieval=float(np.mean([r['retrieval'] for r in group_rows])))
                    stages.append(summary)
                    print(f'seed={seed} d={d} rho={rho:g} task={task} '
                          f'new={summary["new_exclusive"]}/{len(new_rows)} '
                          f'old={summary["old_exclusive"]}/{len(old_rows)} '
                          f'old_survive={summary["old_minima_survived"]}/{len(old_rows)} '
                          f'retrieval(new/old)={summary["new_retrieval"]:.3f}/{summary["old_retrieval"]:.3f} '
                          f'minima={len(minima)} gaussians={len(model.c)}',flush=True)
                    # Save incrementally so interrupted runs retain completed stages.
                    for filename,data in [('per_memory.csv',rows),('stages.csv',stages)]:
                        with (out/filename).open('w',newline='') as f:
                            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    print('Saved:',out.resolve(),flush=True)

if __name__=='__main__':
    main()

