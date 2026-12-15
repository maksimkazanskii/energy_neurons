#!/usr/bin/env python3
"""Summarize spirals_corrected.py results (standard library only)."""
import argparse, csv, statistics as st
from pathlib import Path
from collections import defaultdict

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,default=Path('results/spirals_corrected'))
a=p.parse_args()
with (a.root/'summary.csv').open() as f:
    rows=list(csv.DictReader(f))
groups=defaultdict(list)
seen=set()
for r in rows:
    key=(int(r['width']),int(r['minima_requested']),r['mode'])
    ident=(*key,int(r['seed']))
    if ident in seen: raise ValueError(f'Duplicate run: {ident}')
    seen.add(ident); groups[key].append(r)
if not groups: raise SystemExit('No completed runs.')
def values(rs,k): return [float(r[k]) for r in rs]
def fmt(v,d=2):
    return f'{st.mean(v):.{d}f}'+(f' ± {st.stdev(v):.{d}f}' if len(v)>1 else '')
def ratio(rs,base,k):
    b={r['seed']:float(r[k]) for r in base}
    v=[float(r[k])/b[r['seed']] for r in rs if r['seed'] in b and b[r['seed']]>0]
    return fmt(v) if v else '—'
headers=['Width','Model','Seeds','Train (%)','Test (%)','Delta (pp)','Params','Storage (B)','Storage x','MACs','Gaussians','Train (s)','Infer (ms/sample)','Infer x','Minima verified']
output=[]
for (n,m,mode),rs in sorted(groups.items()):
    base=groups.get((n,0,"mlp"),[]); b={r['seed']:float(r['test_acc']) for r in base}
    delta=[100*(float(r['test_acc'])-b[r['seed']]) for r in rs if r['seed'] in b]
    latency=[float(r['median_inference_batch_ms'])/float(r['inference_batch_size']) for r in rs]
    bl={r['seed']:float(r['median_inference_batch_ms'])/float(r['inference_batch_size']) for r in base}
    lr=[v/bl[r['seed']] for v,r in zip(latency,rs) if bl.get(r['seed'],0)>0]
    output.append([str(n),'MLP' if m==0 else f'{mode}-{m}',str(len(rs)),fmt([100*x for x in values(rs,'train_acc')]),fmt([100*x for x in values(rs,'test_acc')]),fmt(delta) if delta else '—',fmt(values(rs,'trainable_params'),0),fmt(values(rs,'model_tensor_bytes'),0),ratio(rs,base,'model_tensor_bytes'),fmt(values(rs,'linear_macs'),0),fmt(values(rs,'gaussian_evals'),0),fmt(values(rs,'training_seconds')),fmt(latency,4),fmt(lr) if lr else '—',f"{min(int(r['minima_verified_min']) for r in rs)}–{max(int(r['minima_verified_max']) for r in rs)}"])
widths=[max(len(x) for x in col) for col in zip(headers,*output)]
def line(row): return ' | '.join(x.ljust(w) for x,w in zip(row,widths))
md='\n'.join(['| '+line(headers)+' |','| '+' | '.join('-'*w for w in widths)+' |',*['| '+line(r)+' |' for r in output]])
print(md)
print('\nMean ± sample SD across completed seeds; deltas and ratios use paired seeds. Inference ms/sample is batch latency divided by batch size, not single-input latency.')
(a.root/'comparison.md').write_text(md+'\n',encoding='utf-8')
with (a.root/'comparison.csv').open('w',newline='') as f:
    w=csv.writer(f); w.writerow(headers); w.writerows(output)
print(f'Saved {a.root}/comparison.md and comparison.csv')
