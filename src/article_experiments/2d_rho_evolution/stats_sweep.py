#!/usr/bin/env python3
"""Aggregate 2D rho x Gaussian-width sweep into mean ± sample SD tables.

Reads ROOT/sigma_*/seed_*/summary.csv (or ROOT/combined_summary.csv).
Outputs ROOT/stats_sweep.csv, ROOT/stats_sweep.md and ROOT/stats_sweep.tex.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import math
import statistics

METRICS = ('minima', 'exclusive_memories', 'exclusive_fraction',
           'noisy_retrieval', 'basis_count', 'allocations',
           'epsilon_50', 'median_energy_barrier', 'min_hessian_eigenvalue',
           'median_hessian_eigenvalue', 'retrieval_at_0p2', 'conditional_at_0p2')

def read_rows(root):
    paths = sorted(root.glob('sigma_*/seed_*/summary.csv'))
    if paths:
        for path in paths:
            with path.open(newline='') as f:
                for row in csv.DictReader(f):
                    row['sigma'] = path.parent.parent.name.removeprefix('sigma_')
                    row['seed'] = path.parent.name.removeprefix('seed_')
                    yield row
    elif (root / 'combined_summary.csv').exists():
        with (root / 'combined_summary.csv').open(newline='') as f:
            yield from csv.DictReader(f)
    else:
        raise SystemExit(f'No sweep results found under {root}')

def fmt(v, sd, digits=3):
    return f'{v:.{digits}f} ± {sd:.{digits}f}' if math.isfinite(sd) else f'{v:.{digits}f} (n=1)'

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default='results/article/rho_capacity_width_sweep_sep035')
    p.add_argument('--memories', type=int, default=None,
                   help='Optional memory-count filter for Markdown/LaTeX tables')
    a = p.parse_args()
    root = Path(a.root)
    groups = defaultdict(list)
    seen = set()
    for row in read_rows(root):
        key = (float(row['sigma']), int(row['memories']), float(row['rho']))
        identity = (*key, int(row['seed']))
        if identity in seen:
            raise SystemExit(f'Duplicate result: {identity}')
        seen.add(identity)
        groups[key].append(row)
    if not groups:
        raise SystemExit('No data rows')

    results = []
    for (sigma, memories, rho), rows in sorted(groups.items()):
        rec = dict(sigma=sigma, memories=memories, rho=rho, n_seeds=len(rows))
        for metric in METRICS:
            values = [
                float(r[metric])
                for r in rows
                if r.get(metric) not in (None, '')
                   and math.isfinite(float(r[metric]))
            ]
            rec[metric + '_mean'] = statistics.mean(values) if values else float('nan')
            rec[metric + '_sd'] = statistics.stdev(values) if len(values) > 1 else float('nan')
        results.append(rec)
    csv_path = root / 'stats_sweep.csv'
    with csv_path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)

    selected = [r for r in results if a.memories is None or r['memories'] == a.memories]
    if not selected:
        raise SystemExit(f'No rows for memories={a.memories}')
    columns = [('minima', 'Minima'), ('exclusive_memories', 'Exclusive'),
               ('noisy_retrieval', 'Retrieval'), ('basis_count', 'Bases'),
               ('epsilon_50', 'Eps50'), ('median_energy_barrier', 'Barrier'),
               ('min_hessian_eigenvalue', 'Curvature'), ('retrieval_at_0p2', 'Retrieval@0.2')]
    lines = ['# Two-dimensional Gaussian-width × Hebbian-mixing sweep', '',
             'Mean ± sample SD across independent seeds. Retrieval is a fraction (0–1).',
             'Minima are detected stable energy minima, not necessarily unique memories.',
             'The exclusive count measures uniquely assigned target memories.', '',
             '| σ | Memories | ρ | Seeds | ' + ' | '.join(name for _, name in columns) + ' |',
             '|---:|---:|---:|---:|' + '|'.join('---:' for _ in columns) + '|']
    for r in selected:
        fields = [f'{r["sigma"]:g}', str(r['memories']), f'{r["rho"]:g}', str(r['n_seeds'])]
        for metric, _ in columns:
            fields.append(fmt(r[metric+'_mean'], r[metric+'_sd']))
        lines.append('| ' + ' | '.join(fields) + ' |')
    md_path = root / 'stats_sweep.md'
    md_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

    tex = [r'\begin{table*}[t]', r'\centering', r'\small',
           r'\begin{tabular}{' + 'r' * (4 + len(columns)) + '}', r'\hline',
           ' & '.join(['$\\sigma$', '$N$', '$\\rho$', 'Seeds'] + [name for _, name in columns]) + r' \\',
           r'\hline']
    for r in selected:
        fields = [f'{r["sigma"]:g}', str(r['memories']), f'{r["rho"]:g}', str(r['n_seeds'])]
        for metric, _ in columns:
            v, sd = r[metric+'_mean'], r[metric+'_sd']
            fields.append(f'${v:.3f} \\pm {sd:.3f}$' if math.isfinite(sd) else f'${v:.3f}$')
        tex.append(' & '.join(fields) + r' \\')
    tex.extend([r'\hline', r'\end{tabular}',
                r'\caption{Attractor capacity under Gaussian-width and Hebbian-mixing sweeps. Values are mean $\pm$ sample standard deviation across seeds.}',
                r'\label{tab:rho_width_sweep}', r'\end{table*}'])
    tex_path = root / 'stats_sweep.tex'
    tex_path.write_text('\n'.join(tex) + '\n', encoding='utf-8')
    curve_groups = defaultdict(list)
    for path in sorted(root.glob('sigma_*/seed_*/noise_robustness.csv')):
        with path.open(newline='') as f:
            for row in csv.DictReader(f):
                key = (float(row['sigma']), int(row['memories']), float(row['rho']), float(row['noise']))
                curve_groups[key].append(row)
    if curve_groups:
        curve_stats = []
        for (sigma, memories, rho, noise), rows in sorted(curve_groups.items()):
            rec = dict(sigma=sigma, memories=memories, rho=rho, noise=noise, n_seeds=len(rows))
            for metric in ('retrieval_accuracy', 'conditional_recovery'):
                vals = [float(r[metric]) for r in rows if r.get(metric) not in (None, '') and math.isfinite(float(r[metric]))]
                rec[metric+'_mean'] = statistics.mean(vals) if vals else float('nan')
                rec[metric+'_sd'] = statistics.stdev(vals) if len(vals)>1 else float('nan')
            curve_stats.append(rec)
        with (root/'noise_robustness_stats.csv').open('w', newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(curve_stats[0])); w.writeheader(); w.writerows(curve_stats)
    print(f'Aggregated {len(seen)} runs into {len(results)} configurations')
    for path in (csv_path, md_path, tex_path):
        print(path)

if __name__ == '__main__':
    main()
