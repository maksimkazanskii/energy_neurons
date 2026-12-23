#!/usr/bin/env python3
"""Summarize Two Spirals relaxation-depth accuracy and batch latency."""
import argparse
import csv
import json
import statistics as st
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('results/article/spiral_steps'))
    p.add_argument('--extended', type=Path, default=Path('results/article/spiral_steps_extended'))
    p.add_argument('--seeds', type=int, default=10)
    p.add_argument('--minima', type=int, default=4)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    widths = (4, 6, 8, 10)
    steps = (1, 2, 4, 8, 16, 32, 64)
    modes = ('fixed', 'hebbian')
    groups = {}
    batch_sizes = set()
    for T in steps:
        for root in dict.fromkeys((a.root, a.extended)):
            for path in sorted((root / f'T_{T}').glob('seed_*/summary.csv')):
                cfg_path = path.parent / 'config.json'
                if cfg_path.exists():
                    cfg = json.loads(cfg_path.read_text())
                    if int(cfg['steps']) != T or float(cfg['alpha']) != 1 or int(cfg['epochs']) != 500:
                        raise ValueError(f'Incompatible configuration: {cfg_path}')
                else:
                    print(f'Warning: missing config: {cfg_path}')
                with path.open(newline='') as f:
                    for r in csv.DictReader(f):
                        required = ('width', 'seed', 'mode', 'minima_requested', 'test_acc', 'median_inference_batch_ms', 'inference_batch_size')
                        if any(r.get(k) in (None, '') for k in required):
                            continue
                        n, seed, m = (int(r[k]) for k in ('width', 'seed', 'minima_requested'))
                        mode = r['mode']
                        if n not in widths or not 0 <= seed < a.seeds:
                            continue
                        if mode == 'mlp' and m == 0:
                            # Use only the T=1 baseline to avoid counting repeated MLP runs.
                            if T != 1:
                                continue
                            key = ('MLP', n, 'mlp')
                        elif mode in modes and m == a.minima:
                            key = (T, n, mode)
                        else:
                            continue
                        g = groups.setdefault(key, {})
                        if seed in g:
                            raise ValueError(f'Duplicate {key}, seed={seed}: {path}')
                        g[seed] = r
                        batch_sizes.add(int(r['inference_batch_size']))
    if not groups:
        raise SystemExit('No completed results found.')
    if len(batch_sizes) != 1:
        raise ValueError(f'Batch sizes differ: {sorted(batch_sizes)}; batch latencies are not comparable.')
    batch_size = next(iter(batch_sizes))
    out = a.out or a.root
    out.mkdir(parents=True, exist_ok=True)
    header = ['T'] + [f'N{n} {m.title()}' for n in widths for m in modes]
    def fmt(g, field, scale, digits):
        v = [float(r[field]) * scale for r in g.values()]
        if not v:
            return '—'
        s = f'{st.mean(v):.{digits}f}'
        if len(v) > 1:
            s += f' ± {st.stdev(v):.{digits}f}'
        if len(v) != a.seeds:
            s += f' (n={len(v)})'
        return s
    for name, title, field, scale, digits in (
        ('accuracy', 'Test accuracy (%)', 'test_acc', 100, 2),
        ('latency', f'Median inference latency (ms/batch, batch size {batch_size})', 'median_inference_batch_ms', 1, 4),
    ):
        rows = []
        for T in ('MLP', *steps):
            rows.append([str(T)] + [fmt(groups.get((T, n, 'mlp' if T == 'MLP' else mode), {}), field, scale, digits) for n in widths for mode in modes])
        lines = ['| ' + ' | '.join(header) + ' |', '|' + '---:|' * len(header)]
        lines += ['| ' + ' | '.join(r) + ' |' for r in rows]
        md = f'## {title}\n\n' + '\n'.join(lines) + '\n'
        print(md)
        (out / f'{name}_table.md').write_text(md, encoding='utf-8')
        with (out / f'{name}_table.csv').open('w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerows([header, *rows])
    completed = sum(len(g) for k, g in groups.items() if k[0] != 'MLP')
    expected = len(steps) * len(widths) * len(modes) * a.seeds
    print(f'Completed EN results: {completed}/{expected} ({100*completed/expected:.1f}%)')
    print(f'Saved both tables (Markdown and CSV) to {out}')
    print('Latency: mean ± sample SD of per-seed batch medians; MLP baseline from T=1 only.')
    print('Timing comparisons require matching hardware and comparable system load.')


if __name__ == '__main__':
    main()
