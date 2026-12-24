#!/usr/bin/env bash
set -euo pipefail
# Run from repository root. Usage: bash run_cifar100_d4_mechanism.sh [all|units|steps] [threads] [--dry-run]
python -u - "${1:-all}" "${2:-4}" "${3:-}" <<'PY'
import csv, hashlib, itertools, json, math, shutil, subprocess, sys
from pathlib import Path
section, threads, flag = sys.argv[1:]
assert section in ('all','units','steps')
assert int(threads)>0 and flag in ('','--dry-run')
root=Path('results/article/d4_full/cifar100')
engine=Path('src/article_experiments/cifar100_final/cifar100_final.py')
selection=root/'tuning/selected.json'
s=json.loads(selection.read_text()); params=s['params']
models=['identity','knn','rbf','local_rbf','hopfield_iter','local_hopfield','fkm','ae','ae_replay','energy','energy_m','energy_n','energy_mn','energy_mn_nohebb']
assert set(params)==set(models)-{'identity'} and s['n']==5000 and s['budget']==262144
assert s['eval_limit']==500 and s['development_seeds']==[101,102,103]
noise=[0,.5,1,1.5,2,3]; mask=[0,.5,.75,.9,.95]
# Vary one architectural parameter at a time; keep tuned settings fixed.
local_models=['local_rbf','local_hopfield','energy','energy_m','energy_n','energy_mn','energy_mn_nohebb']
step_models=[m for m in local_models if m!='local_rbf']
plan=[(f'units_{u}','units',u,local_models) for u in (1,4,16,64)]
plan += [(f'steps_{t}','steps',t,step_models) for t in (1,4,8,16,32)]
base_engine=engine
new_engine=engine.with_name('cifar100_new_baselines.py')
engine_hashes={e:hashlib.sha256(e.read_bytes()).hexdigest() for e in (base_engine,new_engine)}
# Verify the engines and default cache match the recorded tuning runs.
for m,hp in params.items():
    e=new_engine if m in ('fkm','local_hopfield') else base_engine
    for seed in (101,102,103):
        matches=[json.loads(f.read_text()) for f in (root/'tuning'/m).glob('*/spec.json')]
        if not any(v.get('params')==hp and v.get('seed')==seed and v.get('engine')==engine_hashes[e] and v.get('cache') is None and v.get('dataset')=='cifar100' and v.get('split')=='dev' for v in matches):
            raise RuntimeError(f'Tuning provenance mismatch: {m}, seed {seed}; check engine and cache')
selection_hash=hashlib.sha256(selection.read_bytes()).hexdigest()
def valid(f,meta,spec,cs):
    try:
        if json.loads(meta.read_text())!=spec:return False
        with f.open() as h:r=list(csv.DictReader(h))
        return len(r)==len(cs)*30 and {(int(v['seen']),float(v['noise']),float(v['mask'])) for v in r}==set(itertools.product(cs,noise,mask)) and all(v['model']==spec['model'] and int(v['seed'])==spec['seed'] and 0<=int(v['bytes'])<=spec['budget'] and 0<=float(v['retrieval'])<=1 and all(math.isfinite(float(v[k])) and float(v[k])>=0 for k in ('mse','forgetting','update_seconds','query_seconds')) and int(v['queries'])>0 for v in r)
    except (OSError,ValueError,KeyError):return False
jobs=[(name,key,value,m,seed) for name,key,value,ms in plan if section=='all' or key==section for m in ms for seed in range(5)]
print('Logical runs:',len(jobs),flush=True)
executed=reused=0
for i,(name,key,value,m,seed) in enumerate(jobs,1):
    engine=new_engine if m=='local_hopfield' else base_engine
    engine_hash=engine_hashes[engine]
    n,b=5000,262144
    cs=[100,250,500,750,1000,2000,5000]
    base={'sigma':.30,'novelty':1.6666667,'gamma':1.2,'steps':8,'units':16}|params[m]
    p=base|{key:value}
    spec=dict(model=m,seed=seed,n=n,budget=b,params=p,checkpoints=cs,engine=engine_hash,selection=selection_hash,threads=int(threads),split='test',eval_limit=500,noise=noise,mask=mask)
    folder=root/name; f=folder/f'{m}_{seed}.csv'; meta=f.with_suffix('.json')
    ref=root/'reference'/f.name; refmeta=ref.with_suffix('.json')
    if valid(f,meta,spec,cs):
        print(f'[{i}/{len(jobs)}] REUSE {name} {m} seed={seed}',flush=True)
        reused+=1
        continue
    if p==base and valid(ref,refmeta,spec,cs):
        print(f'[{i}/{len(jobs)}] COPY reference -> {name} {m} seed={seed}',flush=True)
        if flag!='--dry-run':
            folder.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ref,f); shutil.copy2(refmeta,meta)
        reused+=1
        continue
    cmd=[sys.executable,'-u',str(engine),'--models',m,'--seeds',str(seed),'--split','test','--memories',str(n),'--budget',str(b),'--dim','768','--eval-limit','500','--checkpoints',*map(str,cs),'--noises',*map(str,noise),'--masks',*map(str,mask),'--threads',threads,'--out',str(folder)]
    for k,v in p.items():cmd += ['--'+k.replace('_','-'),str(v)]
    executed+=1
    if flag=='--dry-run': print(i,name,' '.join(cmd));continue
    if not valid(f,meta,spec,cs):
        print(f'[{i}/{len(jobs)}] RUN {name} {m} seed={seed}',flush=True)
        folder.mkdir(parents=True,exist_ok=True);meta.unlink(missing_ok=True)
        with f.with_suffix('.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        meta.write_text(json.dumps(spec,sort_keys=True,indent=2))
        if not valid(f,meta,spec,cs):raise RuntimeError(f'Invalid result: {f}')
    else:print(f'[{i}/{len(jobs)}] REUSE {name} {m} seed={seed}',flush=True)
print(f'Finished: {executed} {"planned new" if flag else "executed"} runs; {reused} reused',flush=True)
PY
