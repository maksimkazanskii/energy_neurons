#!/usr/bin/env python3
"""Summarize completed multidimensional Two Spirals runs; standard library only."""
import argparse, csv, math, statistics as st
from collections import defaultdict
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('results/spirals_multidimensional_5seeds'))
    p.add_argument('--minima-mean-column', default='minima_verified_mean',
                   help='CSV column containing the mean detected minima per neuron for each run')
    a=p.parse_args()
    # Prefer worker summaries over a potentially stale merged summary.
    paths=sorted(a.root.glob('seed_*/summary.csv'))
    if not paths:
        paths=[a.root/'summary.csv'] if (a.root/'summary.csv').is_file() else []
    if not paths:
        raise SystemExit(f'No summaries yet under {a.root}. Wait for the first run to finish.')
    rows=[]
    required={'width','mode','minima_requested','seed','train_acc','test_acc',
              'median_inference_batch_ms','inference_batch_size','trainable_params',
              'model_tensor_bytes','linear_macs','gaussian_evals','active_centers',
              'total_training_seconds','adaptation_seconds','minima_verified_min',
              'minima_verified_max','hebb_events'}
    for path in paths:
        with path.open(newline='') as f:
            reader=csv.DictReader(f)
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                print(f'Skipping incomplete or incompatible summary: {path}')
                continue
            batch=[r for r in reader if all(r.get(k) not in (None,'') for k in required) and None not in r]
        rows.extend(batch)
        print(f'{path.parent.name}: {len(batch)} completed runs')
    groups=defaultdict(dict)
    for r in rows:
        if None in r.values(): continue
        key=(int(r['width']),r['mode'],int(r['minima_requested']))
        seed=int(r['seed'])
        if seed in groups[key]: raise ValueError(f'Duplicate run: {key}, seed={seed}')
        groups[key][seed]=r
    if not groups: raise SystemExit('No completed runs.')
    print(f'Collected {sum(map(len,groups.values()))} runs across {len(groups)} configurations.')
    print(f'Seeds found: {sorted({seed for rs in groups.values() for seed in rs})}')
    print('Partial configurations are included; check the Seeds column for completeness.')
    def fmt(v,d=2):
        return ('—' if not v else f'{st.mean(v):.{d}f}'+(f' ± {st.stdev(v):.{d}f}' if len(v)>1 else ''))
    def latency(r): return float(r['median_inference_batch_ms'])/float(r['inference_batch_size'])
    headers=['Width','Model','Wells','d1','d2','Seeds','Train (%)','Test (%)','Delta MLP (pp)','Delta Fixed (pp)','Params','Storage (B)','Storage x','Linear MACs','Gaussian evals','Active centers','Total train (s)','Hebb (s)','Infer (ms/sample)','Infer x','Detected minima/neuron','Minima seeds','Detected minima range','Hebb events']
    output=[]
    for (n,mode,m),rs in sorted(groups.items(),key=lambda x:(x[0][0],x[0][2],{'mlp':0,'fixed':1,'hebbian':2}.get(x[0][1],3))):
        base=groups.get((n,'mlp',0),{}); fixed=groups.get((n,'fixed',m),{})
        def vals(k,scale=1): return [float(r[k])*scale for r in rs.values()]
        def delta(b): return [100*(float(r['test_acc'])-float(b[s]['test_acc'])) for s,r in rs.items() if s in b]
        def ratio(fn): return [fn(r)/fn(base[s]) for s,r in rs.items() if s in base and fn(base[s])>0]
        minima_means=[]
        if mode != 'mlp':
            for seed,r in rs.items():
                lo=float(r['minima_verified_min'])
                hi=float(r['minima_verified_max'])
                raw=r.get(a.minima_mean_column)
                if raw not in (None,''):
                    mean=float(raw)
                    if not math.isfinite(mean) or not lo <= mean <= hi:
                        raise ValueError(f'Invalid minima mean for {(n,mode,m)}, seed={seed}: {raw}')
                    minima_means.append(mean)
                elif lo == hi:
                    # A constant range determines the mean exactly.
                    minima_means.append(lo)
            if len(minima_means) != len(rs):
                print(f'Warning: {(n,mode,m)}: minima means available for '
                      f'{len(minima_means)}/{len(rs)} seeds; mean ± SD unavailable.')
        minima_summary=(fmt(minima_means,1) if mode != 'mlp' and len(minima_means)==len(rs) else '—')
        minima_seeds=str(len(minima_means)) if mode != 'mlp' else '—'
        output.append([str(n),mode,str(m),str(2) if m else '—',str(n) if m else '—',str(len(rs)),fmt(vals('train_acc',100)),fmt(vals('test_acc',100)),fmt(delta(base)),fmt(delta(fixed)) if mode=='hebbian' else '—',fmt(vals('trainable_params'),0),fmt(vals('model_tensor_bytes'),0),fmt(ratio(lambda r:float(r['model_tensor_bytes']))),fmt(vals('linear_macs'),0),fmt(vals('gaussian_evals'),0),fmt(vals('active_centers'),0),fmt(vals('total_training_seconds')),fmt(vals('adaptation_seconds')),fmt([latency(r) for r in rs.values()],4),fmt(ratio(latency)),minima_summary,minima_seeds,(f"{min(vals('minima_verified_min')):.0f}–{max(vals('minima_verified_max')):.0f}" if mode != 'mlp' else '—'),fmt(vals('hebb_events'),0)])
    widths=[max(map(len,col)) for col in zip(headers,*output)]
    def line(row): return '| '+' | '.join(v.ljust(w) for v,w in zip(row,widths))+' |'
    md='\n'.join([line(headers),line(['-'*w for w in widths]),*[line(r) for r in output]])
    print(md)
    print('\nMean ± sample SD; deltas and ratios use matching seeds only. Minima/neuron: mean ± sample SD of per-seed neuron means, reported only when available for every included seed. Constant per-seed ranges determine the mean exactly. Minima are numerically detected, not exhaustive. Total training includes BP and Hebbian adaptation, excludes initialization. Inference is amortized batch latency. Linear MACs exclude relaxation.')
    (a.root/'comparison.md').write_text(md+'\n',encoding='utf-8')
    with (a.root/'comparison.csv').open('w',newline='') as f: csv.writer(f).writerows([headers,*output])
    print(f'Saved {a.root}/comparison.csv and comparison.md')
if __name__=='__main__': main()
