#!/usr/bin/env bash
set -euo pipefail
# Run from repository root. Usage: bash run_cifar100_d4_transfer.sh [reference|all] [threads] [--dry-run]
python -u - "${1:-reference}" "${2:-4}" "${3:-}" <<'PY'
import csv, hashlib, itertools, json, math, shutil, subprocess, sys
from pathlib import Path
section, threads, flag = sys.argv[1:]
assert section in ('all','reference')
assert int(threads)>0 and flag in ('','--dry-run')
root=Path('results/article/d4_full/cifar100_transfer')
engine=Path('src/article_experiments/cifar100_final/cifar100_final.py')
source=Path('results/article/d4_full/omniglot/tuning')
selection=source/'selected.json'
s=json.loads(selection.read_text()); params=s['params']
models=['identity','knn','rbf','local_rbf','hopfield_iter','local_hopfield','fkm','ae','ae_replay','energy','energy_m','energy_n','energy_mn','energy_mn_nohebb']
assert set(params)==set(models)-{'identity'} and s['n']==5000 and s['budget']==262144
assert s['eval_limit']==500 and s['development_seeds']==[101,102,103]
noise=[0,.5,1,1.5,2,3]; mask=[0,.5,.75,.9,.95]
# Include every reference model in both sweeps for a complete comparison.
plan=[('reference',5000,262144)]

base_engine=engine
new_engine=engine.with_name('cifar100_new_baselines.py')
engine_hashes={e:hashlib.sha256(e.read_bytes()).hexdigest() for e in (base_engine,new_engine)}
# Verify source tuning provenance against the Omniglot engine.
source_engine=Path("src/article_experiments/omniglot_final/omniglot_final.py")
source_hash=hashlib.sha256(source_engine.read_bytes()).hexdigest()
for m,hp in params.items():
    e=new_engine if m in ('fkm','local_hopfield') else base_engine
    for seed in (101,102,103):
        matches=[json.loads(f.read_text()) for f in (source/m).glob('*/spec.json')]
        if not any(v.get('params')==hp and v.get('seed')==seed and v.get('engine')==source_hash and v.get('cache') is None and v.get('dataset')=='omniglot' and v.get('split')=='dev' for v in matches):
            raise RuntimeError(f'Tuning provenance mismatch: {m}, seed {seed}; check engine and cache')
selection_hash=hashlib.sha256(selection.read_bytes()).hexdigest()
def valid(f,meta,spec,cs):
    try:
        if json.loads(meta.read_text())!=spec:return False
        with f.open() as h:r=list(csv.DictReader(h))
        return len(r)==len(cs)*30 and {(int(v['seen']),float(v['noise']),float(v['mask'])) for v in r}==set(itertools.product(cs,noise,mask)) and all(v['model']==spec['model'] and int(v['seed'])==spec['seed'] and 0<=int(v['bytes'])<=spec['budget'] and 0<=float(v['retrieval'])<=1 and all(math.isfinite(float(v[k])) and float(v[k])>=0 for k in ('mse','forgetting','update_seconds','query_seconds')) and int(v['queries'])>0 for v in r)
    except (OSError,ValueError,KeyError):return False
jobs=[(name,n,b,m,seed) for name,n,b in plan if section=='all' or name.startswith(section) for m in models for seed in range(5)]
print('Logical runs:',len(jobs),flush=True)
for i,(name,n,b,m,seed) in enumerate(jobs,1):
    engine=new_engine if m in ('fkm','local_hopfield') else base_engine
    engine_hash=engine_hashes[engine]
    cs=[c for c in (100,250,500,750,1000,2000,5000,10000) if c<=n]
    p={'sigma':.30,'novelty':1.6666667,'gamma':1.2,'steps':8,'units':16}|params.get(m,{})
    spec=dict(model=m,seed=seed,n=n,budget=b,params=p,checkpoints=cs,engine=engine_hash,selection=selection_hash,source_dataset='omniglot',target_dataset='cifar100',threads=int(threads),split='test',eval_limit=500,noise=noise,mask=mask)
    canonical='reference' if (n,b)==(5000,262144) else name
    folder=root/canonical; f=folder/f'{m}_{seed}.csv'; meta=f.with_suffix('.json')
    cmd=[sys.executable,'-u',str(engine),'--models',m,'--seeds',str(seed),'--split','test','--memories',str(n),'--budget',str(b),'--dim','768','--eval-limit','500','--checkpoints',*map(str,cs),'--noises',*map(str,noise),'--masks',*map(str,mask),'--threads',threads,'--out',str(folder)]
    for k,v in p.items():cmd += ['--'+k.replace('_','-'),str(v)]
    if flag=='--dry-run': print(i,name,' '.join(cmd));continue
    if not valid(f,meta,spec,cs):
        print(f'[{i}/{len(jobs)}] RUN {name} {m} seed={seed}',flush=True)
        folder.mkdir(parents=True,exist_ok=True);meta.unlink(missing_ok=True)
        with f.with_suffix('.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        meta.write_text(json.dumps(spec,sort_keys=True,indent=2))
        if not valid(f,meta,spec,cs):raise RuntimeError(f'Invalid result: {f}')
    else:print(f'[{i}/{len(jobs)}] REUSE {name} {m} seed={seed}',flush=True)
    if name!=canonical:
        dst=root/name;dst.mkdir(parents=True,exist_ok=True)
        shutil.copy2(f,dst/f.name);shutil.copy2(meta,dst/meta.name)
print('Finished',flush=True)
PY
