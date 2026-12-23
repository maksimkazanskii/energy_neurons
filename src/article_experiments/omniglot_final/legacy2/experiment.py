"""Appendix D reference runs. See README.md."""
import argparse, csv, hashlib, itertools, json, statistics, math
from pathlib import Path
from types import SimpleNamespace
import torch
import engine

SIG=[.1,.2,.3,.5,.8]
GAM=[0.,.01,.1,.4,1.2]
EN=['energy','energy_m','energy_n','energy_mn','energy_mn_nohebb']
OLD={
    'identity':{},
    'knn':dict(sigma=SIG,neighbors=[2,3,5,10,20]),
    **{m:dict(sigma=SIG,novelty=[.25,.5,1.,5/3,3.]) for m in ['rbf','local_rbf']},
    **{m:dict(sigma=SIG,gamma=GAM) for m in ['hopfield_iter','local_hopfield','fkm',*EN]},
    **{m:dict(lr=[.001,.003,.01,.03,.1],ae_updates=[1,2,4,8,16]) for m in ['ae','ae_replay']}
}
# 40 pairs per adaptive model. Preserve the previous 25 in every grid.
import copy
GRIDS=copy.deepcopy(OLD)
for name in EN+['fkm','local_hopfield','hopfield_iter']:
    GRIDS[name]['sigma']=SIG+[1.,1.5,2.]

# Extended gamma search for unnormalized Energy Neurons
for name in ['energy', 'energy_m']:
    GRIDS[name]['gamma'] = [
        0.0, 1e-10, 1e-8, 1e-6, 1e-4,
        1e-3, 1e-2, 1e-1, 0.4, 1.2
    ]

GRIDS['knn']['neighbors'] += [1,40,80]
for name in ['rbf','local_rbf']:
    GRIDS[name]['novelty'] += [.05,.125,2.25]
for name in ['ae','ae_replay']:
    GRIDS[name]['lr'] += [.0003,.005,.02]
NOISE=[0,.5,1,1.5,2,3]
MASK=[0,.5,.75,.9,.95]
BASE=dict(alloc_rms=.5,units=16,steps=8,dim=256,budget=262144,memories=1000,eval_limit=500,
          eval_batch=32,extract_batch=256,ae_width=256,warmup=100,neighbors=5,
          ae_updates=1,replay_batch=16,sigma=.30,novelty=5/3,eta=.035,rho=.95,
          gamma=1.2,step_size=.1,center_eta=.05,lr=.01,train_noise=.2,train_mask=.25,
          replay_fraction=.5,coupling_bytes=0,device='cpu',data='data',noises=NOISE,masks=MASK)
def candidates(model,quick=False):
    grid=GRIDS[model]
    for vals in itertools.product(*((v[0],v[-1]) if quick else v for v in grid.values())):
        yield dict(zip(grid,vals))
def write(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False))
    temp.replace(path)
def split(x):
    used=torch.zeros(len(x),dtype=torch.bool)
    for seed in range(5):
        used[torch.randperm(len(x),generator=torch.Generator().manual_seed(seed))[:10000]]=True
    # run() uses the same permutation for the first 1000 test images.
    return x[~used],x
def score(a,x,m,p,seed,folder):
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/f'{m}_{seed}.csv'
    cfg=SimpleNamespace(**(vars(a)|p|dict(out=str(folder),models=[m])))
    if not file.exists():
        engine.run(cfg,x,seed)
    with file.open() as f: rows=list(csv.DictReader(f))
    conditions={(float(v['noise']),float(v['mask'])) for v in rows}
    if conditions!=set(itertools.product(a.noises,a.masks)) or len(rows)!=len(conditions):
        raise ValueError(f'Incomplete {file}')
    for v in rows:
        if (v['model']!=m or int(v['seed'])!=seed or int(v['seen'])!=a.memories
            or int(v['bytes'])>a.budget or not all(math.isfinite(float(v[k])) for k in ['mse','retrieval'])):
            raise ValueError(f'Invalid row in {file}')
    return tuple(statistics.mean(float(v[k]) for v in rows) for k in ['mse','retrieval'])
def rank(items):
    return sorted(items,key=lambda r:(r['mse'],-r['accuracy']))
def finalists(m,rows):
    # Recreate original top 3 from stage one, including stable tie ordering.
    original=list(itertools.product(*OLD[m].values()))
    prior=[r for r in rows if tuple(r['params'][k] for k in OLD[m]) in original]
    result=[r['params'] for r in prior[:3]]
    # Include the best new candidates and avoid filling remaining slots
    # with duplicates of an identical (MSE, accuracy) pair.
    seen={(r['mse'],r['accuracy']) for r in prior[:3]}
    for r in rows:
        key=r['mse'],r['accuracy']
        if key not in seen and len(result)<6:
            result.append(r['params'])
            seen.add(key)
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['tune','final','both','smoke'])
    parser.add_argument('--dataset',choices=['omniglot','cifar100'],default='omniglot')
    parser.add_argument('--solver',choices=['fp','fixed','scaled'],default='fp')
    parser.add_argument('--models',choices=list(GRIDS),nargs='+',default=list(GRIDS))
    parser.add_argument('--cache')
    parser.add_argument('--out',default='results/temp/d4')
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    quick=args.mode=='smoke'
    root=Path(args.out)/('smoke' if quick else args.dataset)/'d4_v2'/args.solver
    root.mkdir(exist_ok=True,parents=True)
    a=SimpleNamespace(**(BASE|dict(dataset=args.dataset,cache=args.cache,solver=args.solver,
                device=args.device,dim=256 if args.dataset=='omniglot' else 768)))
    if quick:
        a.dim=16;a.units=2;a.memories=8;a.budget=2048;a.steps=2;a.eval_limit=6
        a.noises=[0,1];a.masks=[0,.75]
        x=torch.rand(40,16,generator=torch.Generator().manual_seed(7))
        dev,test=x[:20],x[20:]
    else:
        x=engine.embeddings(a)
        if len(x)!=(32460 if a.dim==256 else 50000) or not torch.isfinite(x).all() or (x.norm(dim=1)==0).any():
            raise ValueError('Invalid data, check cache and zero-norm images')
        dev,test=split(x)
    a.checkpoints=[a.memories]
    if len(dev)<a.memories: raise ValueError('Insufficient development images')
    stamp=dict(config=vars(a),grid=GRIDS,data=hashlib.sha256(x.numpy().tobytes()).hexdigest(),
               code=hashlib.sha256(Path(__file__).read_bytes()+Path(engine.__file__).read_bytes()).hexdigest(),
               torch=str(torch.__version__),threads=args.threads)
    meta=root/'protocol.json'
    if meta.exists() and json.loads(meta.read_text())!=stamp: raise ValueError('Protocol changed. Use a new --out.')
    write(meta,stamp)
    if args.mode!='final':
        for m in args.models:
            pool=list(candidates(m,quick))
            for stage,seeds in enumerate(([101],[101,102,103]),1):
                rows=[]
                for p in pool:
                    tag=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()[:16]
                    vals=[score(a,dev,m,p,s,root/'dev'/m/tag) for s in seeds]
                    mse,acc=map(statistics.mean,zip(*vals))
                    rows.append(dict(params=p,mse=mse,accuracy=acc))
                    print(m,stage,p,round(mse,6),flush=True)
                rows=rank(rows)
                write(root/f'{m}_stage{stage}.json',rows)
                if stage==1: pool=finalists(m,rows)
            write(root/f'{m}_selected.json',rows[0])
    if args.mode!='tune':
        summary=[]
        for m in args.models:
            p=json.loads((root/f'{m}_selected.json').read_text())['params']
            if p!=json.loads((root/f'{m}_stage2.json').read_text())[0]['params']:raise ValueError('Changed selection')
            folder=root/'test'/m
            folder.mkdir(parents=True,exist_ok=True)
            if (folder/'params.json').exists() and json.loads((folder/'params.json').read_text())!=p:raise ValueError('Changed test parameters')
            write(folder/'params.json',p)
            vals=[score(a,test,m,p,s,folder) for s in range(2 if quick else 5)]
            row={'model':m,'params':json.dumps(p,sort_keys=True),'solver':a.solver if m in EN else ''}
            for k,v in zip(['mse','accuracy'],zip(*vals)):
                row[k]=statistics.mean(v);row[k+'_sd']=statistics.stdev(v)
            summary.append(row);print(row,flush=True)
        with (root/('summary.csv' if args.models==list(GRIDS) else 'subset_summary.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(sorted(summary,key=lambda v:v['mse']))
if __name__=='__main__':main()
