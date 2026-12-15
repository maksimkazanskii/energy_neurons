#!/usr/bin/env python3
"""Plot Two Spirals alpha ablation from comparison.md tables."""
import argparse
import re
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def parse_table(text):
    rows = []
    header = None
    for line in text.splitlines():
        if not line.strip().startswith('|'):
            continue
        cells = [x.strip() for x in line.strip().strip('|').split('|')]
        if cells[0] == 'Width':
            header = cells
        elif header and cells[0].isdigit() and len(cells) == len(header):
            rows.append(dict(zip(header, cells)))
    return pd.DataFrame(rows)


def number(value):
    parts = str(value).split('±')
    try:
        return float(parts[0]), float(parts[1]) if len(parts) > 1 else np.nan
    except ValueError:
        return np.nan, np.nan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('results/spirals_sparse_alpha_w4_2500'))
    p.add_argument('--main', type=Path, default=Path('results/spirals_sparse_hebbian_2500_small'))
    p.add_argument('--log', type=Path, help='Optional pasted alpha statistics log instead of directories')
    p.add_argument('--out', type=Path, default=Path('results/spirals_alpha_figures'))
    p.add_argument('--width', type=int, default=4)
    a = p.parse_args()
    frames = []
    def add(alpha, text):
        d = parse_table(text)
        if not d.empty:
            d['Alpha'] = float(alpha)
            frames.append(d)
    if a.log:
        chunks = re.split(r'^========== ALPHA = ([\d.]+) ==========\s*$', a.log.read_text(), flags=re.M)
        for alpha, chunk in zip(chunks[1::2], chunks[2::2]):
            add(alpha, chunk)
    else:
        for folder in sorted(a.root.glob('alpha_*')):
            f = folder / 'comparison.md'
            if f.exists():
                add(folder.name.split('_', 1)[1], f.read_text())
    f = a.main / 'comparison.md'
    if f.exists():
        add(0.5, f.read_text())
    else:
        print('Warning: alpha=0.5 comparison.md not found; omitted.')
    if not frames:
        p.error('No comparison tables found. Run table_spirals_multidimensional.py first.')
    d = pd.concat(frames, ignore_index=True)
    for col in ['Width', 'Wells', 'Seeds']:
        d[col] = pd.to_numeric(d[col])
    d = d[d.Width == a.width].copy()
    d['Model'] = d.Model.str.lower()
    d = d.drop_duplicates(['Alpha','Width','Model','Wells'], keep='last')
    d['order'] = d.Model.map({'mlp':0,'fixed':1,'hebbian':2})
    d = d.sort_values(['Alpha','Wells','order']).drop(columns='order')
    if d.empty:
        p.error('No rows for selected width')
    a.out.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out/'alpha_full.csv', index=False)
    cols = ['Alpha','Model','Wells','Seeds','Detected minima','Train (%)']
    cols += [c for c in ['Val (%)','Validation (%)'] if c in d.columns]
    cols += ['Test (%)','Delta MLP (pp)','Total train (s)','Infer (ms/sample)','Storage (B)']
    compact = d[cols]
    compact.to_csv(a.out/'alpha_table.csv', index=False)
    with (a.out/'alpha_table.md').open('w') as out:
        out.write('| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n')
        for row in compact.itertuples(index=False, name=None):
            out.write('| '+' | '.join(map(str,row))+' |\n')
        out.write('\nMean ± sample SD; minima are detected ranges, not counts averaged across seeds. Training excludes initialization; inference is amortized batch latency.\n')
    complete = d[d.Seeds >= 5]
    if len(complete) != len(d):
        print('Warning: incomplete configurations retained in tables, excluded from plots.')
    # Color and line style encode algorithm; marker shape encodes wells.
    palette = {
        'fixed': {4: '#FFA500', 8: '#D97706', 12: '#B45309', 16: '#92400E'},
        'hebbian': {4: '#79ACD3', 8: '#4682B4', 12: '#32658F', 16: '#234766'},
    }
    markers = {4: 'o', 8: 's', 12: 'D', 16: '^'}
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig, ax = plt.subplots(figsize=(7,4.4), layout='constrained')
    for (model,wells), g in complete.groupby(['Model','Wells']):
        g = g.sort_values('Alpha')
        vals = np.array([number(v) for v in g['Test (%)']])
        if model == 'mlp':
            ax.plot(g.Alpha, vals[:,0], color='#555555', linestyle=':', label='MLP')
            continue
        color = palette.get(model, {}).get(wells, '#777777')
        ax.errorbar(g.Alpha, vals[:,0], yerr=vals[:,1], fmt='none',
                    ecolor=color, alpha=0.5, capsize=2, elinewidth=1)
        ax.plot(g.Alpha, vals[:,0], color=color, alpha=1.0,
                marker=markers.get(wells, 'x'), markerfacecolor='none',
                markeredgecolor=color, linestyle='-' if model=='fixed' else '--',
                label=f'{model.title()} {wells}', linewidth=1.5, markersize=4)
    ax.set(xlabel=r'Energy coupling $\alpha$', ylabel='Test accuracy (%)', xticks=sorted(d.Alpha.unique()))
    ax.grid(axis='y', alpha=.18)
    ax.legend(ncol=2, fontsize=9, frameon=False)
    for ext in ('png','svg'):
        fig.savefig(a.out/f'alpha_accuracy.{ext}', dpi=300)
    plt.close(fig)
    print(f'Saved {len(d)} configurations to {a.out}')

if __name__ == '__main__':
    main()
