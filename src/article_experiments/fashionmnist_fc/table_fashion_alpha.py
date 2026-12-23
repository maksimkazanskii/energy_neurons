#!/usr/bin/env python3
"""Aggregate completed Fashion-MNIST energy-coupling runs (standard library only)."""
import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

FIELDS = {
    'train_pct': ('Train (%)', 'train_acc', 100),
    'val_pct': ('Val (%)', 'val_acc', 100),
    'test_pct': ('Test (%)', 'test_acc', 100),
    'params': ('Parameters', 'trainable_params', 1),
    'centers': ('Centers', 'active_centers', 1),
    'minima': ('Minima', 'detected_minima', 1),
    'storage_kib': ('Storage (KiB)', 'storage_bytes', 1/1024),
    'training_s': ('Training (s)', 'total_training_seconds', 1),
    'inference_us': ('Inference (us/sample)', 'inference_ms_per_sample', 1000),
}


def collect(folder, mode, alpha, seeds, epochs):
    runs = {}
    for path in sorted(folder.rglob(f'{mode}/metrics.json')):
        try:
            m = json.loads(path.read_text())
            seed = int(m['seed'])
            if seed not in seeds:
                continue
            cfg = json.loads((path.parent.parent.parent/'config.json').read_text())
            if (m['mode'] != mode or int(cfg['epochs']) != epochs
                or (mode != 'mlp' and (not math.isclose(float(cfg['alpha']), alpha) or int(cfg['steps']) != 1))
                or int(cfg.get('num_classes', 10)) != 10
                or float(cfg.get('hebb_data_fraction', 1)) != 1
                or int(cfg.get('train_limit', 0)) != 0):
                raise ValueError('configuration mismatch')
            with (path.parent/'history.csv').open() as f:
                hist = list(csv.DictReader(f))
            if not hist or int(hist[-1]['epoch']) != epochs:
                raise ValueError('incomplete history')
            if m.get('evaluation_checkpoint') != 'best_val':
                raise ValueError('not evaluated at best validation')
            epoch = int(m['best_val_epoch'])
            selected = [r for r in hist if int(r['epoch']) == epoch]
            if len(selected) != 1 or not math.isclose(float(selected[0]['val_acc']), float(m['val_acc']), abs_tol=1e-8) or not math.isclose(max(float(r['val_acc']) for r in hist), float(m['val_acc']), abs_tol=1e-8):
                raise ValueError('best validation mismatch')
            row = dict(alpha='MLP' if alpha is None else alpha, model=mode, seed=seed, best_val_epoch=epoch)
            for key, (_, source, scale) in FIELDS.items():
                v = float(m[source])*scale
                if not math.isfinite(v):
                    raise ValueError(f'nonfinite {source}')
                row[key] = v
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f'WARNING: skipping {path}: {exc}')
            continue
        if seed in runs:
            raise ValueError(f'Duplicate seed {seed}: {folder}/{mode}')
        runs[seed] = row
    return [runs[s] for s in sorted(runs)]


def write_csv(path, rows, fields):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def fmt(mean, sd):
    if mean is None: return '--'
    if sd is None: return f'{mean:.2f}'
    return f'{mean:.2f} ± {sd:.2f}'


def _matches(path, alpha):
    try:
        return math.isclose(float(path.name.removeprefix('alpha_')), alpha)
    except ValueError:
        return False

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('results/article/fashionmnist/alpha'))
    p.add_argument('--out', type=Path)
    p.add_argument('--alphas', default='0,0.25,0.5,0.75,1.0')
    p.add_argument('--seeds', default='0,1,2,3,4')
    p.add_argument('--epochs', type=int, default=50)
    a = p.parse_args()
    seeds = set(map(int, a.seeds.split(',')))
    alphas = sorted(set(map(float, a.alphas.split(','))))
    if not a.root.is_dir(): p.error(f'Root not found: {a.root}')
    out = a.out or a.root.parent/'tables'/'alpha'
    out.mkdir(parents=True, exist_ok=True)
    groups = [(None, 'mlp', a.root/'mlp')]
    for alpha in alphas:
        candidates = [p for p in a.root.glob('alpha_*') if p.is_dir() and _matches(p, alpha)]
        if len(candidates) > 1:
            p.error(f'Duplicate alpha directories for {alpha}: {candidates}')
        folder = candidates[0] if candidates else a.root/f'alpha_{alpha:g}'
        groups.extend((alpha, m, folder) for m in ('fixed','hebbian'))
    raw, summary, display = [], [], []
    for t, mode, folder in groups:
        rows = collect(folder, mode, t, seeds, a.epochs)
        raw.extend(rows)
        r = dict(alpha='MLP' if t is None else t, model=mode, n=len(rows), expected=len(seeds))
        cells = [str(r['alpha']), mode, f'{len(rows)}/{len(seeds)}']
        for key in FIELDS:
            vals = [x[key] for x in rows]
            mean = st.mean(vals) if vals else None
            sd = st.stdev(vals) if len(vals)>1 else None
            r[key+'_mean'], r[key+'_sd'] = mean, sd
            cells.append(fmt(mean, sd))
        summary.append(r); display.append(cells)
    headers = ['Alpha','Model','Seeds']+[x[0] for x in FIELDS.values()]
    md = '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'
    md += '\n'.join('| '+' | '.join(row)+' |' for row in display)+'\n'
    print(md)
    print(f'Completed: {len(raw)}/{len(groups)*len(seeds)} runs')
    write_csv(out/'fashion_alpha_per_seed.csv', raw, ['alpha','model','seed','best_val_epoch',*FIELDS])
    write_csv(out/'fashion_alpha_summary.csv', summary, list(summary[0]))
    (out/'fashion_alpha.md').write_text(md, encoding='utf-8')
    keys = ['val_pct','test_pct','centers','storage_kib','training_s','inference_us']
    lines = [r'\begin{table*}[t]',r'\centering',r'\small',r'\begin{tabular}{llrrrrrrr}',r'\toprule',r'$\alpha$ & Model & $n$ & Val (\%) & Test (\%) & Centers & Storage (KiB) & Training (s) & Inference ($\mu$s/sample) \\',r'\midrule']
    for r in summary:
        cells = [str(r['alpha']), {'mlp':'MLP','fixed':'Fixed EN','hebbian':'Hebbian EN'}[r['model']], str(r['n'])]
        for key in keys:
            m,s = r[key+'_mean'],r[key+'_sd']
            cells.append('--' if m is None else (f'${m:.2f}$' if s is None else f'${m:.2f} \\pm {s:.2f}$'))
        lines.append(' & '.join(cells)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\caption{Fashion-MNIST energy-coupling ablation at $T=1$ (best-validation checkpoints). Mean and sample standard deviation across completed seeds. Training and inference timings were recorded during parallel runs.}',r'\label{tab:fashion_alpha}',r'\end{table*}']
    (out/'fashion_alpha.tex').write_text('\n'.join(lines)+'\n')
    print(f'Saved statistics to {out}')

if __name__ == '__main__':
    main()
