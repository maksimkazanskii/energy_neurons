#!/usr/bin/env python3
import argparse,csv,json,statistics as st
from pathlib import Path
from collections import defaultdict
p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('results/cifar100_full_energy_50_h10')); a=p.parse_args()
if not a.root.is_dir(): p.error(f'Missing directory: {a.root}')
g=defaultdict(dict); done=set()
for f in sorted(a.root.rglob('metrics.json')):
    r=json.loads(f.read_text()); k=(r['size'],int(r['wells']),r['model']); s=int(r['seed'])
    if s in g[k]: raise SystemExit(f'Duplicate run: {k}, seed {s}')
    g[k][s]=r; done.add(f.parent)
def fmt(v,d=2):
    return '—' if not v else f'{st.mean(v):.{d}f}'+(f' ± {st.stdev(v):.{d}f}' if len(v)>1 else '')
def table(h,rows):
    return '\n'.join(['| '+' | '.join(h)+' |','| '+' | '.join(['---']*len(h))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
fields=[('train_acc','Train %',100,2),('val_acc','Val %',100,2),('test_acc','Test %',100,2),('trainable_params','Params',1,0),('model_tensor_bytes','Storage MiB',1/1048576,3),('active_centers','Centers',1,0),('total_training_seconds','Train s',1,2),('hebb_seconds','Hebb s',1,2),('inference_ms_per_sample','Infer ms/image',1,4)]
h=['Size','Wells','Model','n']+[x[1] for x in fields]+['Δ CNN pp','Δ Fixed pp']; rows=[]; numeric=[]
for (size,m,mode),runs in sorted(g.items(),key=lambda x: (['tiny','small','medium'].index(x[0][0]),x[0][1],['cnn','fixed','hebbian'].index(x[0][2]))):
    row=[size,m,mode,len(runs)]; rec=dict(size=size,wells=m,model=mode,n=len(runs))
    def add(name,v,d=2):
        row.append(fmt(v,d)); rec[name+'_mean']=st.mean(v) if v else ''; rec[name+'_sd']=st.stdev(v) if len(v)>1 else ''; rec[name+'_n']=len(v)
    for f,label,scale,d in fields: add(f,[float(r[f])*scale for r in runs.values()],d)
    for name,key,enabled in [('delta_cnn_pp',(size,0,'cnn'),mode!='cnn'),('delta_fixed_pp',(size,m,'fixed'),mode=='hebbian')]:
        other=g.get(key,{}); add(name,[100*(r['test_acc']-other[s]['test_acc']) for s,r in runs.items() if s in other] if enabled else [])
    rows.append(row); numeric.append(rec)
progress=[]
for f in sorted(a.root.rglob('history.csv')):
    with f.open() as stream: rr=list(csv.DictReader(stream))
    if not rr: continue
    r=rr[-1]; cfg=f.parent.parent/'config.json'; target=json.loads(cfg.read_text()).get('epochs','?') if cfg.exists() else '?'
    progress.append([str(f.parent.relative_to(a.root)),f'{r["epoch"]}/{target}',f'{100*float(r["train_acc"]):.2f}',f'{100*float(r["val_acc"]):.2f}','complete' if f.parent in done else 'incomplete'])
report='# Completed runs\n\n'+(table(h,rows) if rows else 'No completed runs yet.')+'\n\n# Training progress\n\n'+(table(['Run','Epoch','Train %','Val %','Status'],progress) if progress else 'No histories yet.')+'\n\nMean ± sample SD across seeds; single seed: mean only. Accuracy deltas use matched seeds. Training time includes initialization, BP and Hebbian updates, excluding evaluation. Inference is batch throughput per image. Hebbian runs include shared warmup cost.\n'
print(report); (a.root/'comparison.md').write_text(report)
if numeric:
    with (a.root/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(numeric[0])); w.writeheader(); w.writerows(numeric)
