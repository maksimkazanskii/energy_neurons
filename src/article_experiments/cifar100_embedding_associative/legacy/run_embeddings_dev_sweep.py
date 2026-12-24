#!/usr/bin/env python3
"""Exploratory EN tuning using frozen development caches; no original files changed."""
import argparse
import itertools
from pathlib import Path
import numpy as np
import run_embeddings as core

MODELS = ['energy', 'energy_n', 'energy_mn_nohebb']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['gamma','units','steps','hebb','matched','all'], default='gamma')
    p.add_argument('--validate', action='store_true', help='Evaluate selected configurations on all three dev seeds')
    p.add_argument('--root', type=Path, default=core.DEFAULT_ROOT)
    p.add_argument('--data', default='data/cifar100')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--image-size', type=int, default=128)
    p.add_argument('--extract-batch', type=int, default=64)
    p.add_argument('--eval-limit', type=int, default=500)
    p.add_argument('--eval-batch', type=int, default=16)
    p.add_argument('--finalists', type=int, default=3)
    a=p.parse_args()
    a.dim=512; a.memories=5000; a.budget=262144; a.synthetic=False; a.cache_hashes={}
    import torch
    torch.set_num_threads(a.threads)
    core.load_protocol(a)
    out=a.root/'exploratory_en'; out.mkdir(parents=True,exist_ok=True)
    caches={}
    def evaluate(model,hp,seed=101):
        if seed not in caches:
            caches[seed]=core.load_cache(a,seed,'dev')
            a.cache_hashes['dev',seed]=core.sha(core.cache_path(a,seed,'dev'))
        folder=out/'runs'/model/core.digest(hp)
        r,m=core.score(core.execute(a,model,hp,seed,'dev',caches[seed],folder,[5000]),5000)
        return float(r),float(m)
    def sweep(stage,model,configs):
        results=[]
        for hp in configs:
            r,m=evaluate(model,hp)
            results.append(dict(model=model,**hp,retrieval=r,mse=m))
            print(f'{stage} {model}: {100*r:.4f}% MSE={m:.6f} {hp}',flush=True)
        results.sort(key=lambda v:(-v['retrieval'],v['mse']))
        core.write_csv(out/f'{stage}_{model}.csv',results)
        best={k:v for k,v in results[0].items() if k not in ('model','retrieval','mse')}
        core.write_json(out/f'{stage}_{model}.json',best)
        print('WINNER',stage,model,results[0],flush=True)
        return best
    import json
    stages=['gamma','units','steps','hebb','matched'] if a.stage=='all' else [a.stage]
    for stage in stages:
        if stage=='matched':
            base=json.loads((out/'steps_energy_n.json').read_text())
            for model in MODELS:
                sweep(stage,model,[base])
            continue
        for model in MODELS:
            if stage=='hebb':
                base=json.loads((out/f'steps_{model}.json').read_text())
                configs=[base|{'eta':v} for v in ([0,.001,.01,.035,.1] if model!='energy_mn_nohebb' else [0])]
            elif stage=='gamma':
                configs=[dict(gamma=g,sigma=s,novelty=2.5,units=16,steps=8) for g,s in itertools.product([0,.1,.3,.6,1.2,2.4],[.1,.2,.3,.6])]
            else:
                previous='gamma' if stage=='units' else 'units'
                base=json.loads((out/f'{previous}_{model}.json').read_text())
                configs=[base|{stage:v} for v in ([1,2,4,8,16,32,64] if stage=='units' else [1,2,4,8,16,32])]
            best=sweep(stage,model,configs)
    if a.validate:
        rows=[]
        for model in ['identity',*MODELS]:
            hp={} if model=='identity' else json.loads((out/f'{"hebb" if a.stage=="all" else stages[-1]}_{model}.json').read_text())
            scores=[evaluate(model,hp,s) for s in core.SEEDS]
            r,m=np.array(scores).T
            rows.append(dict(model=model,params=json.dumps(hp,sort_keys=True),retrieval=float(r.mean()),retrieval_std=float(r.std(ddof=1)),mse=float(m.mean()),mse_std=float(m.std(ddof=1))))
            print(f'{model}: {100*r.mean():.4f} +/- {100*r.std(ddof=1):.4f}% MSE={m.mean():.6f}',flush=True)
        core.write_csv(out/f'validation_{stages[-1]}.csv',rows)
        if 'matched' in stages:
            base=json.loads((out/'steps_energy_n.json').read_text())
            rows=[]
            for model in MODELS:
                for eta in ([0,.001,.01,.035,.1] if model!='energy_mn_nohebb' else [0]):
                    hp=base|{'eta':eta}
                    r,m=np.array([evaluate(model,hp,s) for s in core.SEEDS]).T
                    rows.append(dict(model=model,eta=eta,params=json.dumps(hp,sort_keys=True),retrieval=float(r.mean()),retrieval_std=float(r.std(ddof=1)),mse=float(m.mean()),mse_std=float(m.std(ddof=1))))
                    print(f'MATCHED {model} eta={eta}: {100*r.mean():.4f}% MSE={m.mean():.6f}',flush=True)
            core.write_csv(out/'validation_matched_hebb.csv',rows)

if __name__=='__main__': main()
