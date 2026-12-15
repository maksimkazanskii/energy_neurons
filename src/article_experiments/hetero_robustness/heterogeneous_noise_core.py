#!/usr/bin/env python3
"""Heterogeneous-noise robustness using the UNMODIFIED core Neuron implementation.

Put this script beside one_neuron_adaptive_gaussian.py, or pass --core PATH.
The core controls training, basis allocation, energy, Hessian and retrieval.
Only the experimental input-noise generator and measurement code live here.
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

FAMILIES = ('gaussian', 'laplace', 'student_t', 'skewed', 'uniform')


def parse_list(s, cast=int):
    return [cast(v.strip()) for v in s.split(',') if v.strip()]


def load_core(path):
    spec = importlib.util.spec_from_file_location('gaussian_neuron_core', path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load core: {path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in ('Neuron', 'make_patterns', 'min_curvature'):
        if not hasattr(mod, name):
            raise RuntimeError(f'Core is missing {name}')
    return mod


def noise(rng, family, shape):
    if family == 'gaussian':
        return rng.standard_normal(shape)
    if family == 'laplace':
        return rng.laplace(size=shape) / np.sqrt(2)
    if family == 'student_t':
        return rng.standard_t(5, size=shape) * np.sqrt(3/5)
    if family == 'skewed':
        return rng.exponential(size=shape) - 1
    if family == 'uniform':
        return rng.uniform(-np.sqrt(3), np.sqrt(3), size=shape)
    raise ValueError(family)


def save_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, keys, metrics):
    out = []
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    for key, group in sorted(groups.items()):
        item = dict(zip(keys, key))
        item['n_seeds'] = len({r['seed'] for r in group})
        for metric in metrics:
            v = np.array([r[metric] for r in group], dtype=float)
            v = v[np.isfinite(v)]
            item[metric + '_mean'] = float(v.mean()) if len(v) else np.nan
            item[metric + '_sd'] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
            item[metric + '_n'] = len(v)
        out.append(item)
    return out


def run_one(core, args, seed, d, condition, patterns, assignments, spacing, train_order):
    sigma_raw = args.sigma * np.sqrt(d / args.sigma_reference_dim)
    sigma = min(sigma_raw, args.sigma_cap) if args.sigma_scaling == 'capped' else sigma_raw
    sd = args.input_noise * min(1., np.sqrt(args.noise_reference_dim/d)) if args.noise_scaling == 'fixed-norm' else args.input_noise
    model = core.Neuron(np.empty((0, d)), sigma, args.kappa, args.input_pull,
                        args.eta, args.decay, args.novelty_threshold,
                        args.basis_count, args.initial_weight)
    # Common training order and seed; different distributions are the intended intervention.
    train_rng = np.random.default_rng(np.random.SeedSequence([seed, d, 3003]))
    total = len(train_order)
    for step, i in enumerate(train_order, 1):
        family = assignments[i] if condition == 'mixed' else 'gaussian'
        u = patterns[i] + sd * noise(train_rng, family, d)
        model.update(u, args.rho)
        if args.verbose and step % max(1, total//10) == 0:
            print(f'  {condition} seed={seed} d={d} {step}/{total} centers={len(model.c)}', flush=True)

    clean = np.array([model.retrieve(p) for p in patterns])
    tol = args.merge_tol * spacing
    labels = np.empty(args.memories, dtype=int)
    representatives = []
    for i, z in enumerate(clean):
        index = next((j for j, rep in enumerate(representatives) if np.linalg.norm(z-rep) < tol), None)
        if index is None:
            index = len(representatives)
            representatives.append(z)
        labels[i] = index
    counts = np.bincount(labels, minlength=len(representatives))
    exclusive = counts[labels] == 1
    stable = np.array([np.linalg.norm(model.energy_grad(z)[1]) <= args.grad_tol and
                       core.min_curvature(model, z) > args.curvature_tol for z in clean])
    valid = exclusive & stable

    memory_rows = []
    # Every (seed, dimension, memory, family, epsilon, trial) cue is paired
    # across training conditions. The core Neuron remains unchanged.
    for mode in args.eval_modes.split(','):
        mode = mode.strip()
        for eps in parse_list(args.epsilons, float):
            for family in FAMILIES:
                for i, p in enumerate(patterns):
                    rng = np.random.default_rng(np.random.SeedSequence([
                        seed, d, i, FAMILIES.index(family),
                        int(round(eps * 1000000)), 1 if mode == 'fixed_norm' else 2, 5005]))
                    stats = dict(retrieval=0, classification=0, cue_classification=0,
                                 gain=0., improved=0, endpoint_shift=0., cue_distance=0.,
                                 final_distance=0.)
                    for _ in range(args.trials):
                        xi = noise(rng, family, d)
                        if mode == 'fixed_norm':
                            xi = xi / max(np.linalg.norm(xi), 1e-12)
                        elif mode == 'variance_matched':
                            xi = xi / np.sqrt(d)
                        else:
                            raise ValueError('Unknown eval mode: ' + mode)
                        cue = p + eps * spacing * xi
                        z = model.retrieve(cue)
                        # Nearest-pattern accuracy is NOT attractor recovery.
                        cue_pred = int(np.argmin(np.linalg.norm(patterns - cue, axis=1)))
                        pred = int(np.argmin(np.linalg.norm(patterns - z, axis=1)))
                        cue_dist = float(np.linalg.norm(cue - clean[i]))
                        final_dist = float(np.linalg.norm(z - clean[i]))
                        stats['cue_classification'] += (cue_pred == i)
                        stats['classification'] += (pred == i)
                        stats['retrieval'] += bool(valid[i] and final_dist < args.success_tol_factor * tol)
                        stats['gain'] += (cue_dist - final_dist)
                        stats['improved'] += (final_dist < cue_dist - 1e-10)
                        stats['endpoint_shift'] += final_dist
                        stats['cue_distance'] += cue_dist
                        stats['final_distance'] += final_dist
                    memory_rows.append(dict(
                        seed=seed, dimension=d, condition=condition, eval_mode=mode,
                        epsilon=eps, test_family=family, memory=i,
                        train_family=assignments[i] if condition == 'mixed' else 'gaussian',
                        exclusive=int(exclusive[i]), stable=int(stable[i]), valid=int(valid[i]),
                        **{k: v / args.trials for k, v in stats.items()}))

    run_rows = []
    for mode in args.eval_modes.split(','):
        mode = mode.strip()
        for eps in parse_list(args.epsilons, float):
            for family in FAMILIES:
                subset = [r for r in memory_rows if r['eval_mode'] == mode
                          and r['epsilon'] == eps and r['test_family'] == family]
                item = dict(seed=seed, dimension=d, condition=condition,
                            eval_mode=mode, epsilon=eps, test_family=family,
                            sigma=sigma, noise_sd=sd, spacing=spacing, centers=len(model.c),
                            exclusive=int(exclusive.sum()), stable=int(stable.sum()),
                            valid=int(valid.sum()))
                for k in ('retrieval', 'classification', 'cue_classification', 'gain',
                          'improved', 'endpoint_shift', 'cue_distance', 'final_distance'):
                    item[k] = float(np.mean([r[k] for r in subset]))
                item['conditional_retrieval'] = (float(np.mean([
                    r['retrieval'] for r in subset if r['valid']])) if valid.any() else np.nan)
                run_rows.append(item)
    return memory_rows, run_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--core', type=Path, default=Path(__file__).with_name('one_neuron_adaptive_gaussian.py'))
    p.add_argument('--dims', default='16,32,64,128')
    p.add_argument('--seeds', default='0,1,2,3,4')
    p.add_argument('--memories', type=int, default=50)
    p.add_argument('--steps-per-pattern', type=int, default=1600)
    p.add_argument('--trials', type=int, default=20)
    p.add_argument('--rho', type=float, default=.95)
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
    p.add_argument('--merge-tol', type=float, default=.08)
    p.add_argument('--success-tol-factor', type=float, default=2.)
    p.add_argument('--grad-tol', type=float, default=1e-4)
    p.add_argument('--curvature-tol', type=float, default=1e-6)
    p.add_argument('--epsilons', default='0.05,0.10,0.20,0.30,0.50,0.75,1.00')
    p.add_argument('--eval-modes', default='fixed_norm,variance_matched',
                   help='fixed_norm: fixed perturbation length; variance_matched: matched coordinate variance')
    p.add_argument('--verbose', action='store_true')
    p.add_argument('--out', type=Path, default=Path('results/article/heterogeneous_noise_sweep'))
    a = p.parse_args()
    if any(v < 0 for v in parse_list(a.epsilons, float)):
        p.error('epsilons must be nonnegative')
    if any(m.strip() not in ('fixed_norm', 'variance_matched') for m in a.eval_modes.split(',')):
        p.error('eval-modes must contain fixed_norm and/or variance_matched')
    if a.memories < 5 or a.memories % len(FAMILIES) or a.trials < 1 or a.steps_per_pattern < 1:
        p.error('memories must be divisible by five; trials and steps must be positive')
    core = load_core(a.core)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'config.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}, indent=2))
    all_memory, all_runs = [], []
    for seed in parse_list(a.seeds):
        for d in parse_list(a.dims):
            rng = np.random.default_rng(np.random.SeedSequence([seed,d,1001]))
            patterns = core.make_patterns(rng, a.memories, d, a.radius, a.min_separation)
            distances = cdist(patterns, patterns)
            np.fill_diagonal(distances, np.inf)
            spacing = float(np.median(distances.min(axis=1)))
            assignments = list(FAMILIES) * (a.memories//len(FAMILIES))
            np.random.default_rng(np.random.SeedSequence([seed,d,1101])).shuffle(assignments)
            train_order = np.repeat(np.arange(a.memories), a.steps_per_pattern)
            np.random.default_rng(np.random.SeedSequence([seed,d,2002])).shuffle(train_order)
            for condition in ('gaussian_control','mixed'):
                mrows, rrows = run_one(core,a,seed,d,condition,patterns,assignments,spacing,train_order)
                all_memory.extend(mrows)
                all_runs.extend(rrows)
                save_csv(a.out/'per_memory.csv',all_memory)
                save_csv(a.out/'per_seed.csv',all_runs)
                save_csv(a.out/'summary.csv',summarize(all_runs,
                                                       ('dimension','condition','eval_mode','epsilon','test_family'),
                                                       ('exclusive','stable','valid','retrieval','conditional_retrieval','classification',
                                                        'cue_classification','gain','improved','endpoint_shift','centers')))
                print(f'FINISHED seed={seed} d={d} {condition}: valid={rrows[0]["valid"]}/{a.memories} centers={rrows[0]["centers"]}',flush=True)
    print('Saved to',a.out.resolve(),flush=True)

if __name__=='__main__':
    main()
