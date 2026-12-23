#!/usr/bin/env python3
"""Aggregate completed Fashion-MNIST Hebbian runs; standard library only."""
import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

FIELDS = {'train_pct':'Train (%)','val_pct':'Val (%)','test_pct':'Test (%)',
          'centers':'Centers','initial_minima':'Initial minima','minima_l1':'L1 minima',
          'minima_l2':'L2 minima','minima':'Total minima','per_neuron':'Minima/neuron',
          'reduction_pct':'Reduction (%)','seconds':'Time (s)'}

def collect(folder, epochs, seeds):
    runs = {}
    for path in sorted(folder.rglob('hebbian/metrics.json')):
        m = json.loads(path.read_text())
        seed = int(m['seed'])
        if seed not in seeds: continue
        if seed in runs: raise ValueError(f'Duplicate seed {seed} in {folder}')
        with (path.parent/'history.csv').open() as f: hist = list(csv.DictReader(f))
        if not hist or int(hist[-1]['epoch']) != epochs:
            print(f'WARNING: skipping incomplete or mismatched run {path}'); continue
        if m.get('evaluation_checkpoint') != 'best_val':
            print(f'WARNING: skipping run not reevaluated at best validation: {path}'); continue
        epoch = int(m['best_val_epoch'])
        selected = [r for r in hist if int(r['epoch']) == epoch]
        if len(selected) != 1:
            raise ValueError(f'Expected exactly one history row for epoch {epoch}: {path}')
        last = selected[0]
        if not math.isclose(float(last['val_acc']), float(m['val_acc']), abs_tol=1e-8):
            raise ValueError(f'Validation accuracy mismatch: {path}')
        if int(float(last['active_centers'])) != int(m['active_centers']):
            raise ValueError(f'Active center mismatch: {path}')
        def total(row):
            return float(row['minima_l1'])+float(row['minima_l2'])
        initial = next((total(r) for r in hist if float(r['active_centers'])>0),None) if 'minima_l1' in last else None
        minima = float(m['detected_minima'])
        l1 = float(last['minima_l1']) if 'minima_l1' in last else None
        l2 = float(last['minima_l2']) if 'minima_l2' in last else None
        if l1 is not None and l1+l2 != minima: raise ValueError(f'History/checkpoint minima mismatch: {path}')
        runs[seed] = dict(seed=seed,best_val_epoch=epoch,train_pct=100*m['train_acc'],val_pct=100*m['val_acc'],test_pct=100*m['test_acc'],centers=m['active_centers'],initial_minima=initial,minima_l1=l1,minima_l2=l2,minima=minima,per_neuron=m['minima_per_neuron_mean'],reduction_pct=100*(1-minima/initial) if initial and float(last['active_centers'])>0 else None,seconds=m['total_training_seconds'])
    missing = sorted(set(seeds)-runs.keys())
    if missing: print(f'WARNING: {folder}: missing seeds {missing}')
    return list(runs.values())

def write_csv(path, rows, fields):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def report(name, groups, out):
    raw=[]; summary=[]; display=[]
    for label,runs in groups:
        raw.extend(dict(setting=label,**r) for r in runs)
        row=dict(setting=label,n=len(runs)); cells=[str(label),str(len(runs))]
        for key in FIELDS:
            vals=[float(r[key]) for r in runs if r[key] is not None and math.isfinite(float(r[key]))]
            mean=st.mean(vals) if vals else None; sd=st.stdev(vals) if len(vals)>1 else None
            row.update({key+'_mean':mean,key+'_sd':sd,key+'_n':len(vals)})
            cells.append(f'{mean:.2f} ± {sd:.2f}' if sd is not None else f'{mean:.2f} (n=1)' if mean is not None else '—')
        summary.append(row); display.append(cells)
    headers=['Setting','n',*FIELDS.values()]
    md='| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(r)+' |' for r in display)+'\n'
    (out/f'{name}.md').write_text(md); print('\n'+name+'\n'+md)
    write_csv(out/f'{name}_summary.csv',summary,list(summary[0]))
    write_csv(out/f'{name}_per_seed.csv',raw,['setting','seed','best_val_epoch',*FIELDS])
    # Compact LaTeX table, suitable for appendix; no resizing.
    keys=['test_pct','centers','minima_l1','minima_l2','minima','reduction_pct']
    lines=[r'\begin{table}[t]',r'\centering',r'\scriptsize',r'\begin{tabular}{lrrrrrr}',r'\toprule',r'Setting & Test (\%) & Centers & L1 & L2 & Minima & Reduction (\%) \\',r'\midrule']
    for r in summary:
        cells=[str(r['setting']).replace('%',r'\%')]
        for k in keys:
            m,s=r[k+'_mean'],r[k+'_sd']; cells.append(f'${m:.2f} \\pm {s:.2f}$' if s is not None else f'{m:.2f}' if m is not None else '--')
        lines.append(' & '.join(cells)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\caption{'+name.replace('_',' ')+r'. Best-validation checkpoints; mean and sample standard deviation across available seeds.}',r'\end{table}']
    (out/f'{name}.tex').write_text('\n'.join(lines)+'\n')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('results/article/fashionmnist/attractor')); p.add_argument('--reference',type=Path,default=Path('results/article/fashionmnist/steps/T_16')); p.add_argument('--out',type=Path); p.add_argument('--epochs',type=int,default=50); p.add_argument('--seeds',default='0,1,2,3,4'); a=p.parse_args()
    seeds=list(map(int,a.seeds.split(','))); out=a.out or Path('results/article/fashionmnist/tables/attractor'); out.mkdir(parents=True,exist_ok=True)
    ref=collect(a.reference,a.epochs,seeds)
    fractions=[(f'{int(f*100)}%',collect(a.root/'fraction'/f'fraction_{f}',a.epochs,seeds)) for f in (.1,.2,.4,.8)]+[('100%',ref)]
    classes=[(str(k),collect(a.root/'classes'/f'classes_{k}',a.epochs,seeds)) for k in (2,4,6,8)]+[('10',ref)]
    report('data_fraction',fractions,out); report('class_count',classes,out)
    print(f'Saved tables to {out}')
if __name__=='__main__': main()
