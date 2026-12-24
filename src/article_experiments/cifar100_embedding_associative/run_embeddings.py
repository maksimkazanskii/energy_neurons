#!/usr/bin/env python3
"""Separate CIFAR-100 embedding experiment; run from repository root."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = ['identity','mean','knn','rbf','local_rbf','hopfield_iter','local_hopfield',
          'fkm','ae','ae_replay','energy','energy_m','energy_n','energy_mn',
          'energy_mn_nohebb']
LABELS = dict(zip(MODELS, ['Identity','Running mean','kNN','RBF','Local RBF','Hopfield',
    'Local Hopfield','FKM','AE','AE-Replay','EN','EN-M','EN-N','EN-MN','EN-MN-NoHebb']))
# Provisional levels are used ONLY for the synthetic plumbing test.
# Real runs must load the frozen development-only protocol.
NOISE = [0,.025,.05,.1,.2,.4]
MASK = [0,.05,.1,.2,.35]
CAL_NOISE = [0,.001,.0025,.005,.01,.015,.02,.025,.03,.04,.05,.075,.1,.15,.2,.3,.4,.6]
CAL_MASK = [0,.001,.0025,.005,.0075,.01,.015,.02,.025,.035,.05,.075,.1,.15,.2,.35,.5,.75]
NOISE_TARGETS = [.90,.75,.55,.35,.15]
MASK_TARGETS = [.85,.65,.40,.15]
CAL_SEED, CAL_N, CAL_QUERIES = 101, 5000, 200
DEFAULT_ROOT = Path('results/article/cifar100_embeddings_gallery_free_raw')
TAU = .1
PAIRS = list(itertools.product(NOISE, MASK))
SEEDS = [101,102,103]
FINAL_SEEDS = list(range(5))
BASE = dict(sigma=.30,novelty=1.6666667,gamma=1.2,steps=8,units=16,
            eta=.035,rho=.95,step_size=.1,center_eta=.05,lr=.01,
            train_noise=.2,train_mask=.25,replay_fraction=.5,
            ae_width=256,warmup=100,neighbors=1,ae_updates=1,replay_batch=16,
            coupling_bytes=0)
S = [.05,.1,.2,.3,.6]
SPACES = {
    **{m:dict(sigma=S,novelty=[.5,1.,1.6666667,2.5,4.])
       for m in ['rbf','local_rbf','energy','energy_m','energy_n','energy_mn','energy_mn_nohebb']},
    **{m:dict(sigma=[.05,.1,.2,.3,.6],novelty=[.25,.5,1.,2.,4.],gamma=[0,.3,1.2])
       for m in ['energy','energy_m','energy_n','energy_mn','energy_mn_nohebb']},
    'knn':dict(neighbors=[1,3,5,10,20],sigma=S),
    'hopfield_iter':dict(sigma=S,steps=[1,4,8,16,32]),
    'local_hopfield':dict(sigma=S,steps=[1,4,8,16,32]),
    'fkm':dict(sigma=[.1,.25,.5,1.,2.],steps=[1,4,8,16,32]),
    **{m:dict(lr=[.001,.003,.01,.03,.1],ae_updates=[1,2,4,8,16])
       for m in ['ae','ae_replay']},
}
VERSION = 'resnet18-native512-gallery-free-pixel-v1'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()[:20]
def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)); tmp.replace(path)
def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    tmp.replace(path)
def checkpoints(n):
    return sorted(set([c for c in (100,250,500,750,1000,2000,5000) if c<=n]+[n]))
def query_indices(i,limit,seed):
    import torch
    if i<=limit: return torch.arange(i)
    half=limit//2
    return torch.cat([torch.arange(half),
        torch.randperm(i-half,generator=torch.Generator().manual_seed(seed+77))[:limit-half]+half])
def dev_ids():
    import torch
    used=torch.zeros(50000,dtype=torch.bool)
    for seed in FINAL_SEEDS:
        used[torch.randperm(50000,generator=torch.Generator().manual_seed(seed))[:10000]]=True
    return torch.arange(50000)[~used]
def stream_ids(a,seed,split):
    import torch
    pool=dev_ids() if split=='dev' else torch.arange(50000)
    if a.memories>len(pool): raise ValueError('Insufficient disjoint images')
    return pool[torch.randperm(len(pool),generator=torch.Generator().manual_seed(seed))[:a.memories]]
def identity_spec(a):
    return dict(version=VERSION,dim=a.dim,image_size=a.image_size,
                data=str(Path(a.data).resolve()),synthetic=a.synthetic,
                encoder='synthetic' if a.synthetic else 'ResNet18_IMAGENET1K_V1',
                representation='native_avgpool_512_l2_sqrt_d',
                source_resolution=32,mask_type='shared_rgb_pixel',
                protocol_sha=a.protocol_sha,noises=NOISE,masks=MASK,
                threads=a.threads,extract_batch=a.extract_batch,
                implementation=sha(Path(__file__)))
def experiment_spec(a):
    return dict(recovery_mse_threshold=TAU,embedding=identity_spec(a), engine=sha(HERE/'memory_engine.py'),
                memories=a.memories,budget=a.budget,eval_limit=a.eval_limit,
                eval_batch=a.eval_batch,threads=a.threads,
                noises=NOISE,masks=MASK,device='cpu',tune_seeds=SEEDS,
                tune_finalists=a.finalists)
def cache_path(a,seed,split):
    return a.root/'cache'/digest(identity_spec(a))/f'{split}_{seed}_n{a.memories}_q{a.eval_limit}.pt'
def atomic_torch_save(obj,path):
    import torch
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); tmp.replace(path)

class Encoder:
    def __init__(self,a):
        import torch
        from torchvision.models import resnet18, ResNet18_Weights
        self.torch=torch; self.a=a
        net=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        net.fc=torch.nn.Identity()
        self.net=net.eval().requires_grad_(False)
        self.mean=torch.tensor([.485,.456,.406])[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225])[None,:,None,None]
    def features(self,pixels):
        import torch.nn.functional as F
        out=[]
        with self.torch.inference_mode():
            for chunk in pixels.split(self.a.extract_batch):
                # Small input size for inexpensive CPU feature extraction.
                v=F.interpolate(chunk,size=(self.a.image_size,)*2,mode='bilinear',align_corners=False,antialias=True)
                out.append(self.net((v-self.mean)/self.std).clone())
        return self.torch.cat(out).float()

def get_dataset(a):
    from torchvision.datasets import CIFAR100
    return CIFAR100(a.data,train=True,download=True)

def pixels_for(dataset,ids):
    import torch
    # Native 32x32 pixels; no downsampling before the encoder.
    return torch.from_numpy(dataset.data[ids.numpy()].copy()).permute(0,3,1,2).float()/255

def embed_native(enc,v,a):
    import torch.nn.functional as F
    z=enc.features(v)
    if z.ndim!=2 or z.shape[1]!=a.dim:
        raise ValueError('Expected native 512-dimensional ResNet-18 features')
    return F.normalize(z,dim=1)*math.sqrt(a.dim)

def corruption_draws(raw,indices,seed):
    import torch
    uniform=[]; gaussian=[]
    for j in indices:
        g=torch.Generator().manual_seed(seed+123+int(j)*1009)
        # One Bernoulli event per spatial pixel, shared by all RGB channels.
        uniform.append(torch.rand((1,raw.shape[-2],raw.shape[-1]),generator=g))
        gaussian.append(torch.randn(raw.shape[1:],generator=g))
    return torch.stack(uniform),torch.stack(gaussian)

def corrupt_pixels(raw,uniform,gaussian,noise,mask,rms):
    return (raw+noise*rms*gaussian).clamp(0,1)*(uniform>=mask)

def calibration_spec(a):
    import torch, torchvision, platform
    return dict(version=VERSION,implementation=sha(Path(__file__)),
        encoder='ResNet18_IMAGENET1K_V1',source_resolution=32,
        image_size=a.image_size,dim=a.dim,extract_batch=a.extract_batch,
        threads=a.threads,data=str(Path(a.data).resolve()),
        torch=str(torch.__version__),torchvision=str(torchvision.__version__),
        numpy=str(np.__version__),python=platform.python_version(),
        calibration_seed=CAL_SEED,stream_size=CAL_N,recovery_mse_threshold=TAU,queries=CAL_QUERIES,
        noise_candidates=CAL_NOISE,mask_candidates=CAL_MASK,
        noise_targets=NOISE_TARGETS,mask_targets=MASK_TARGETS,
        mask_type='shared_rgb_pixel',normalization='L2_sqrt_512',
        rms_fit_seed=42,rms_fit_count=4096,
        gate='clean>=.99; each axis >=2 intermediate [.10,.90], max>=.50, min<=.50; >=4 combined conditions >.05; nonclean mean>.05')

def select_levels(scores,targets):
    """Fixed lexicographic tie-break among ascending candidate subsets.
    scores maps nonzero candidate levels to Identity accuracy in [0,1].
    """
    levels=sorted(k for k in scores if k>0)
    if len(levels)<len(targets): raise ValueError('Too few calibration candidates')
    return [0]+list(min(itertools.combinations(levels,len(targets)),
        key=lambda v:(sum((scores[k]-t)**2 for k,t in zip(v,targets)),v)))

def calibration_gate(grid,noises,masks):
    # Predeclared floor/ceiling diagnostic. No learned-memory results are used.
    axes=[[grid[(n,0)] for n in noises[1:]], [grid[(0,m)] for m in masks[1:]]]
    combined=[grid[(n,m)] for n in noises[1:] for m in masks[1:]]
    nonclean=[value for pair,value in grid.items() if pair!=(0,0)]
    problems=[]
    if grid[(0,0)]<.99: problems.append('Clean Identity accuracy below 99%')
    for name,values in zip(('noise','mask'),axes):
        if sum(.10<=v<=.90 for v in values)<2 or max(values)<.50 or min(values)>.50:
            problems.append(f'{name} axis lacks sufficient difficulty range')
    if sum(v>.05 for v in combined)<4:
        problems.append('Combined conditions mostly at the floor')
    if np.mean(nonclean)<=.05: problems.append('Mean corrupted Identity accuracy <=5%')
    return problems

def calibrate(a):
    """Choose six noise and five mask levels on seed 101, without tuning any model."""
    import torch
    if a.synthetic: raise ValueError('Calibration is for real CIFAR-100 only')
    path=a.root/'protocol.json'
    if path.exists():
        load_protocol(a)
        print('Existing frozen protocol:',NOISE,MASK,flush=True)
        return
    spec=calibration_spec(a)
    ds=get_dataset(a)
    pool=dev_ids(); rng=torch.Generator().manual_seed(42)
    fit=pool[torch.randperm(len(pool),generator=rng)[:4096]]
    rms=float(pixels_for(ds,fit).square().mean().sqrt())
    if not math.isfinite(rms) or rms<=0: raise ValueError('Invalid development RMS')
    ids=stream_ids(SimpleNamespace(memories=CAL_N),CAL_SEED,'dev')
    ix=query_indices(CAL_N,CAL_QUERIES,CAL_SEED)
    raw=pixels_for(ds,ids); enc=Encoder(a)
    print(f'Calibration: encoding {CAL_N} clean development images...',flush=True)
    clean=embed_native(enc,raw,a)[ix]; target=raw[ix]
    uniform,gaussian=corruption_draws(target,ix,CAL_SEED)
    scores={}
    def evaluate(n,m):
        pair=(n,m)
        if pair not in scores:
            z=clean if pair==(0,0) else embed_native(
                enc,corrupt_pixels(target,uniform,gaussian,n,m,rms),a)
            scores[pair]=float(((z-clean).square().mean(1)<=TAU).float().mean())
            print(f'CAL noise={n:g} mask={m:g} identity={100*scores[pair]:.2f}%',flush=True)
        return scores[pair]
    ns={n:evaluate(n,0) for n in CAL_NOISE}
    ms={m:evaluate(0,m) for m in CAL_MASK}
    noises=select_levels(ns,NOISE_TARGETS)
    masks=select_levels(ms,MASK_TARGETS)
    grid={pair:evaluate(*pair) for pair in itertools.product(noises,masks)}
    candidates=a.root/'calibration_candidates.csv'
    gridfile=a.root/'calibration_grid.csv'
    write_csv(candidates,[dict(axis=axis,level=level,accuracy=score,queries=CAL_QUERIES)
                         for axis,values in [('noise',ns),('mask',ms)]
                         for level,score in values.items()])
    write_csv(gridfile,[dict(noise=n,mask=m,accuracy=v,queries=CAL_QUERIES)
                        for (n,m),v in grid.items()])
    problems=calibration_gate(grid,noises,masks)
    diagnostic=dict(spec=spec,noises=noises,masks=masks,pixel_rms=rms,
        calibration_stream_ids=ids.tolist(),calibration_query_positions=ix.tolist(),
        rms_fit_ids=fit.tolist(),combined_plot_mask=masks[2],
        calibration_candidates_sha=sha(candidates),calibration_grid_sha=sha(gridfile),
        gate_problems=problems)
    write_json(a.root/'calibration_diagnostic.json',diagnostic)
    print('SELECTED NOISE:',noises,'MASK:',masks,flush=True)
    if problems:
        raise SystemExit('Calibration did not pass the predeclared coverage check: '
            +'; '.join(problems)+'. No protocol frozen. Review calibration CSVs; '
            'if needed use a new root and --image-size 224.')
    write_json(path,diagnostic)
    load_protocol(a)
    print(f'Frozen protocol: {path}',flush=True)

def load_protocol(a):
    global NOISE,MASK,PAIRS
    if a.synthetic:
        NOISE=[0,.025,.05,.1,.2,.4]; MASK=[0,.05,.1,.2,.35]
        PAIRS=list(itertools.product(NOISE,MASK))
        a.protocol_sha='synthetic-fixed-grid-v3'; a.pixel_rms=None
        return
    path=a.root/'protocol.json'
    if not path.exists():
        raise SystemExit(f'No frozen protocol at {path}; run calibrate first')
    protocol=json.loads(path.read_text())
    if protocol['spec']!=calibration_spec(a):
        raise ValueError('Protocol source/environment/options changed; use matching settings or a new root')
    if protocol['gate_problems']: raise ValueError('Calibration has not passed')
    candidates=a.root/'calibration_candidates.csv'; gridfile=a.root/'calibration_grid.csv'
    if sha(candidates)!=protocol['calibration_candidates_sha'] or sha(gridfile)!=protocol['calibration_grid_sha']:
        raise ValueError('Calibration records changed')
    with candidates.open() as f: rows=list(csv.DictReader(f))
    ns={float(r['level']):float(r['accuracy']) for r in rows if r['axis']=='noise'}
    ms={float(r['level']):float(r['accuracy']) for r in rows if r['axis']=='mask'}
    if set(ns)!=set(CAL_NOISE) or set(ms)!=set(CAL_MASK):
        raise ValueError('Invalid calibration candidates')
    noises=select_levels(ns,NOISE_TARGETS); masks=select_levels(ms,MASK_TARGETS)
    if noises!=protocol['noises'] or masks!=protocol['masks']:
        raise ValueError('Protocol levels differ from deterministic selection')
    with gridfile.open() as f: rows=list(csv.DictReader(f))
    grid={(float(r['noise']),float(r['mask'])):float(r['accuracy']) for r in rows}
    if set(grid)!=set(itertools.product(noises,masks)) or calibration_gate(grid,noises,masks):
        raise ValueError('Invalid calibration coverage')
    NOISE=noises; MASK=masks; PAIRS=list(itertools.product(NOISE,MASK))
    a.protocol_sha=sha(path); a.pixel_rms=float(protocol['pixel_rms'])
    if not math.isfinite(a.pixel_rms) or a.pixel_rms<=0: raise ValueError('Invalid noise scale')
    print(f'Protocol: noise={NOISE}; mask={MASK}',flush=True)

def prepare(a,seed,split):
    import torch
    import torch.nn.functional as F
    path=cache_path(a,seed,split)
    if path.exists(): return load_cache(a,seed,split)
    ids=stream_ids(a,seed,split)
    ix={i:query_indices(i,a.eval_limit,seed) for i in checkpoints(a.memories)}
    union=torch.unique(torch.cat(list(ix.values())))
    rng=torch.Generator().manual_seed(42)
    if a.synthetic:
        # Only a plumbing test; never a scientific result.
        x=F.normalize(torch.randn(a.memories,a.dim,generator=rng),dim=1)*math.sqrt(a.dim)
        queries=[]
        for noise,mask in PAIRS:
            q=x[union].clone()
            for row,j in enumerate(union):
                g=torch.Generator().manual_seed(seed+123+int(j)*1009)
                keep=torch.rand(a.dim,generator=g)>=mask
                q[row]=(q[row]+noise*torch.randn(a.dim,generator=g))*keep
            queries.append(q)
        encode_seconds=0.; rms=None
    else:
        ds=get_dataset(a)
        enc=Encoder(a)
        rms=a.pixel_rms
        start=time.perf_counter()
        pixels=pixels_for(ds,ids)
        x=embed_native(enc,pixels,a)
        raw=pixels[union]
        uniform,gaussian=corruption_draws(raw,union,seed)
        queries=[]
        for noise,mask in PAIRS:
            if noise==0 and mask==0: q=x[union].clone()
            else:
                # Noise in pixel space, scaled by a fixed development RMS.
                # Clipping and pixel masks precede the encoder; neither the clean
                # query norm nor the pixel mask is passed to the memory models.
                q=embed_native(enc,corrupt_pixels(raw,uniform,gaussian,noise,mask,rms),a)
            queries.append(q)
        encode_seconds=time.perf_counter()-start
        del pixels,enc,ds
    obj=dict(spec=identity_spec(a),seed=seed,split=split,ids=ids,union=union,
             clean=x,queries=torch.stack(queries),checkpoints=list(ix),
             eval_limit=a.eval_limit,encode_seconds=encode_seconds,pixel_rms=rms,protocol_sha=a.protocol_sha)
    atomic_torch_save(obj,path)
    print(f'Prepared {split} seed={seed}, {len(union)} unique evaluated queries, {encode_seconds:.1f}s encoding',flush=True)
    return load_cache(a,seed,split)

def load_cache(a,seed,split):
    import torch
    path=cache_path(a,seed,split)
    obj=torch.load(path,map_location='cpu',weights_only=True)
    if (obj['spec']!=identity_spec(a) or obj['seed']!=seed or obj['split']!=split
        or obj['checkpoints']!=checkpoints(a.memories) or obj['eval_limit']!=a.eval_limit
        or not torch.equal(obj['ids'],stream_ids(a,seed,split))
        or obj['clean'].shape!=(a.memories,a.dim)
        or obj['queries'].shape!=(len(PAIRS),len(obj['union']),a.dim)
        or not torch.isfinite(obj['clean']).all() or not torch.isfinite(obj['queries']).all()):
        raise ValueError(f'Invalid cache {path}')
    if obj['protocol_sha']!=a.protocol_sha or obj['pixel_rms']!=a.pixel_rms:
        raise ValueError('Pixel corruption protocol changed; use a fresh experiment root')
    expected=torch.unique(torch.cat([query_indices(i,a.eval_limit,seed) for i in obj['checkpoints']]))
    if not torch.equal(expected,obj['union']): raise ValueError('Invalid cached query indices')
    return obj

def execute(a,model,hp,seed,split,cache,folder,cs):
    import torch
    from memory_engine import Bank,AE,FKM,RunningMean
    spec=dict(experiment=experiment_spec(a),model=model,params=hp,seed=seed,split=split,
              checkpoints=cs,cache_sha=a.cache_hashes[(split,seed)])
    f=folder/f'{model}_{seed}.csv'; meta=f.with_suffix('.json')
    try:
        if json.loads(meta.read_text())==spec:
            with f.open() as h: rows=list(csv.DictReader(h))
            if (len(rows)==len(cs)*len(PAIRS) and
                {(int(r['seen']),float(r['noise']),float(r['mask'])) for r in rows}==set(itertools.product(cs,NOISE,MASK)) and
                all(r['model']==model and int(r['seed'])==seed and 0<=float(r['retrieval'])<=1 and
                    0<=int(r['bytes'])<=a.budget and int(r['queries'])>0 and
                    all(math.isfinite(float(r[k])) and float(r[k])>=0
                        for k in ('mse','forgetting','update_seconds','query_seconds')) for r in rows)):
                return rows
    except (OSError,ValueError,KeyError): pass
    meta.unlink(missing_ok=True)
    print('RUN',model,seed,split,hp,flush=True)
    args=SimpleNamespace(**(BASE|hp|dict(device='cpu',budget=a.budget)))
    torch.manual_seed(seed)
    bank=(None if model=='identity' else AE(args,a.dim,model,seed) if model.startswith('ae')
          else RunningMean(args,a.dim,model,seed) if model=='mean' else FKM(args,a.dim,model,seed) if model=='fkm' else Bank(args,a.dim,model,seed))
    size=0 if bank is None else bank.bytes()
    if size>a.budget: raise ValueError(f'{model}: memory budget exceeded ({size})')
    x=cache['clean']; rows=[]; peaks={}; update_time=0.
    for i,v in enumerate(x,1):
        t=time.perf_counter()
        if bank is not None: bank.update(v[None])
        update_time+=time.perf_counter()-t
        if i not in cs: continue
        if model=='fkm':
            t=time.perf_counter(); bank.prepare_retrieval(); update_time+=time.perf_counter()-t
        ix=query_indices(i,a.eval_limit,seed)
        positions=torch.searchsorted(cache['union'],ix)
        target=x[ix]
        for k,(noise,mask) in enumerate(PAIRS):
            q=cache['queries'][k,positions]
            correct=[]; errors=[]; t=time.perf_counter()
            for start in range(0,len(ix),a.eval_batch):
                end=start+a.eval_batch; batch=q[start:end]
                # Pixel masks have no coordinatewise meaning after a nonlinear encoder.
                keep=torch.ones_like(batch,dtype=torch.bool)
                z=batch if bank is None else bank.retrieve(batch,keep)
                err=(z-target[start:end]).square().mean(1)
                correct.extend((err<=TAU).tolist())
                errors.extend(err.tolist())
            elapsed=time.perf_counter()-t
            old=peaks.setdefault((noise,mask),{})
            forget=[max(0,old[int(j)]-float(c)) for j,c in zip(ix,correct) if int(j) in old]
            for j,c in zip(ix,correct): old[int(j)]=max(old.get(int(j),0),float(c))
            row=dict(model=model,seed=seed,seen=i,noise=noise,mask=mask,
                     retrieval=float(np.mean(correct)),mse=float(np.mean(errors)),
                     forgetting=float(np.mean(forget)) if forget else 0.,
                     bytes=0 if bank is None else bank.bytes(),update_seconds=update_time,
                     query_seconds=elapsed,queries=len(ix))
            if not all(math.isfinite(float(v)) for key,v in row.items() if key!='model'):
                raise ValueError(f'Nonfinite output from {model}')
            rows.append(row)
    write_csv(f,rows); write_json(meta,spec)
    return rows

def score(rows,n):
    final=[r for r in rows if int(r['seen'])==n]
    return np.mean([float(r['retrieval']) for r in final]),np.mean([float(r['mse']) for r in final])
def caches(a,seeds,split):
    out={}
    for seed in seeds:
        out[seed]=prepare(a,seed,split)
        a.cache_hashes[(split,seed)]=sha(cache_path(a,seed,split))
    return out
def grid(model):
    space=SPACES[model]; keys=list(space)
    result=[dict(zip(keys,v)) for v in itertools.product(*(space[k] for k in keys))]
    random.Random(2027).shuffle(result)
    return result
def tune(a):
    root=a.root/'tuning'; selected_path=root/'selected.json'
    spec=experiment_spec(a)
    selected=json.loads(selected_path.read_text()) if selected_path.exists() else dict(spec=spec,params={})
    if selected['spec']!=spec: raise ValueError('Experiment changed; use a different --root')
    models=[m for m in a.models if m not in ('identity','mean')]
    if not models: raise ValueError('Identity requires no tuning')
    cc=caches(a,SEEDS,'dev')
    for model in models:
        ranked=[]
        for p in grid(model):
            folder=root/model/digest(p)
            rows=execute(a,model,p,101,'dev',cc[101],folder,[a.memories])
            r,m=score(rows,a.memories); ranked.append((float(r),float(m),p))
        ranked.sort(key=lambda v:(-v[0],v[1]))
        finalists=[]
        for _,_,p in ranked[:a.finalists]:
            scores=[score(execute(a,model,p,s,'dev',cc[s],root/model/digest(p),
                                  [a.memories]),a.memories) for s in SEEDS]
            finalists.append((float(np.mean([v[0] for v in scores])),
                              float(np.mean([v[1] for v in scores])),p))
        finalists.sort(key=lambda v:(-v[0],v[1]))
        selected['params'][model]=finalists[0][2]
        selected['development_cache_sha']={str(s):a.cache_hashes[('dev',s)] for s in SEEDS}
        write_json(root/model/'ranking.json',dict(stage1=ranked,finalists=finalists))
        write_json(selected_path,selected)
        print('WINNER',model,finalists[0],flush=True)

def final(a):
    selected=json.loads((a.root/'tuning'/'selected.json').read_text())
    if selected['spec']!=experiment_spec(a): raise ValueError('Selection does not match experiment')
    if selected.get('development_cache_sha')!={str(s):sha(cache_path(a,s,'dev')) for s in SEEDS}:
        raise ValueError('Development cache changed after tuning')
    missing=set(a.models)-{'identity','mean'}-set(selected['params'])
    if missing: raise ValueError(f'Tune these models first: {sorted(missing)}')
    manifest=a.root/'selection.json'
    if manifest.exists() and json.loads(manifest.read_text())!=selected:
        raise ValueError('Selection changed after final evaluation; use a new root')
    write_json(manifest,selected)
    cc=caches(a,FINAL_SEEDS,'test')
    for model in a.models:
        for seed in FINAL_SEEDS:
            execute(a,model,selected['params'].get(model,{}),seed,'test',cc[seed],
                    a.root/'reference',checkpoints(a.memories))

def report(a):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selected=json.loads((a.root/'selection.json').read_text())
    if selected['spec']!=experiment_spec(a): raise ValueError('Selection does not match experiment')
    files=[]
    for model in a.models:
        for seed in FINAL_SEEDS:
            f=a.root/'reference'/f'{model}_{seed}.csv'
            meta=json.loads(f.with_suffix('.json').read_text())
            if (meta['experiment']!=selected['spec'] or meta['params']!=selected['params'].get(model,{})
                or meta['seed']!=seed or meta['model']!=model or meta['split']!='test'
                or meta['cache_sha']!=sha(cache_path(a,seed,'test'))):
                raise ValueError(f'Invalid run provenance: {f}')
            d=pd.read_csv(f)
            if (len(d)!=len(checkpoints(a.memories))*len(PAIRS)
                or set(zip(d.seen,d.noise,d['mask']))!=set(itertools.product(checkpoints(a.memories),NOISE,MASK))
                or not (d.model==model).all() or not (d.seed==seed).all()
                or not np.isfinite(d[['retrieval','mse','forgetting','bytes','update_seconds','query_seconds','queries']]).all().all()
                or (d.bytes>a.budget).any() or (d.queries<=0).any()):
                raise ValueError(f'Invalid run data: {f}')
            files.append(d[d.seen==a.memories])
    d=pd.concat(files,ignore_index=True); g=d.groupby(['model','seed'])
    v=g[['retrieval','mse','forgetting']].mean()
    v[['retrieval','forgetting']]*=100
    v['storage_kib']=g.bytes.max()/1024
    v['update_ms']=g.update_seconds.max()*1000/a.memories
    v['evaluation_ms']=g.query_seconds.sum()*1000/g.queries.sum()
    out=a.root/'report'; out.mkdir(parents=True,exist_ok=True)
    v.to_csv(out/'per_seed.csv')
    summary=v.groupby(level=0).agg(['mean','std']).reindex(a.models)
    summary.to_csv(out/'summary.csv'); print(summary.round(3).to_string())
    d.to_csv(out/'conditions.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,
                         'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(15,4.2))
    styles=['-','--','-.',':'] 
    for ax,(sub,key,title) in zip(axes,[(d[d['mask']==0],'noise','Gaussian noise'),
        (d[d.noise==0],'mask','Masking'),(d[d['mask']==MASK[2]],'noise',f'Noise + {100*MASK[2]:g}% masking')]):
        for j,model in enumerate(a.models):
            s=sub[sub.model==model].groupby(key).retrieval.agg(['mean','std'])*100
            identity=model=='identity'; en=model.startswith('energy')
            color='black' if identity else '#e6550d' if en else plt.cm.tab10(j%10)
            ls=':' if identity else ({'energy':':','energy_m':'--','energy_n':'-.','energy_mn':'-','energy_mn_nohebb':(0,(10,4))}[model] if en else styles[j%4])
            ax.plot(s.index,s['mean'],label=LABELS[model],color=color,linestyle=ls,
                    marker='o',ms=3,lw=1.8 if identity or en else 1.2,zorder=10 if identity else 3)
            ax.fill_between(s.index.to_numpy(),np.clip((s['mean']-s['std']).to_numpy(),0,100),
                            np.clip((s['mean']+s['std']).to_numpy(),0,100),color=color,alpha=.12)
        ax.set(title=title,xlabel='Pixel noise multiplier' if key=='noise' else 'Pixel masking probability',
               ylabel='Retrieval accuracy (%)',ylim=(-3,103)); ax.grid(alpha=.18)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=6,loc='lower center',frameon=False)
    fig.tight_layout(rect=(0,.13,1,1))
    for ext in ('png','pdf'): fig.savefig(out/f'robustness_embeddings.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    # Separate encoder overhead, not included in memory update/evaluation times.
    import torch
    times=[]
    for seed in FINAL_SEEDS:
        c=torch.load(cache_path(a,seed,'test'),map_location='cpu',weights_only=True)
        times.append(dict(seed=seed,encoding_seconds=c['encode_seconds'],
                          clean_embeddings=a.memories,unique_query_images=len(c['union']),
                          query_conditions=len(PAIRS)-1,pixel_noise_rms=c['pixel_rms']))
    write_csv(out/'encoder_cost.csv',times)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['calibrate','prepare','tune','final','report'])
    p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--data',default='data/cifar100')
    p.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
    p.add_argument('--memories',type=int,default=5000)
    p.add_argument('--dim',type=int,choices=[512],default=512,
                   help='Native ResNet-18 output dimension (fixed; no projection)')
    p.add_argument('--image-size',type=int,default=128)
    p.add_argument('--budget',type=int,default=262144)
    p.add_argument('--eval-limit',type=int,default=500)
    p.add_argument('--eval-batch',type=int,default=16)
    p.add_argument('--extract-batch',type=int,default=64)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--finalists',type=int,default=3)
    p.add_argument('--synthetic',action='store_true')
    a=p.parse_args()
    if len(set(a.models))!=len(a.models): p.error('Duplicate models')
    if not (1<=a.memories<=10000 and 1<=a.finalists<=25 and
            min(a.eval_limit,a.eval_batch,a.threads,a.extract_batch)>0 and a.image_size>=32):
        p.error('Invalid configuration')
    if a.budget<4*(a.dim+16)+128: p.error('Insufficient budget')
    # Never point the new experiment at the original result folders.
    if 'embeddings_gallery_free_raw' not in a.root.name: p.error('--root basename must contain embeddings_gallery_free_raw to keep past experiments separate')
    if a.synthetic and 'synthetic' not in a.root.name: p.error('Use a separate synthetic embeddings root')
    import torch
    torch.set_num_threads(a.threads)
    torch.manual_seed(42)
    a.cache_hashes={}
    if a.mode=='calibrate':
        calibrate(a); return
    load_protocol(a)
    if a.mode=='prepare': caches(a,SEEDS,'dev')
    elif a.mode=='tune': tune(a)
    elif a.mode=='final': final(a)
    else: report(a)
if __name__=='__main__': main()
