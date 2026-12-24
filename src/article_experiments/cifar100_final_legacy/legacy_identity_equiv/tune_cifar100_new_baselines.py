""""Resumable, deterministic single-stage full-grid tuning and frozen final evaluation."""
import argparse,csv,hashlib,itertools,json,math,random,subprocess,sys
from pathlib import Path
from plan import NOISE,MASK,checkpoints
HERE=Path(__file__).resolve().parent
BASE=dict(sigma=.30,novelty=1.6666667,gamma=1.2,steps=8,units=16)
# Identical grids to the new-baseline Omniglot tuning.
SPACES={
 'local_hopfield':dict(sigma=[.05,.1,.2,.3,.6],steps=[1,4,8,16,32]),
 'fkm':dict(sigma=[.1,.25,.5,1.,2.],steps=[1,4,8,16,32]),
}
def candidates(model,limit):
 space=SPACES[model]; keys=list(space)
 grid=[BASE|dict(zip(keys,v)) for v in itertools.product(*(space[k] for k in keys))];random.Random(2027).shuffle(grid);return grid[:limit]
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()[:16]
def write(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True));tmp.replace(path)
def execute(a,model,p,seed,out,n,b,split,cs):
 spec=dict(model=model,params=p,seed=seed,n=n,budget=b,split=split,checkpoints=cs,engine=hashlib.sha256((HERE/'cifar100_new_baselines.py').read_bytes()).hexdigest(),cache=str(Path(a.cache).resolve()) if a.cache else 'default',synthetic=a.synthetic,data=str(Path(a.data).resolve()))
 f=out/f'{model}_{seed}.csv';meta=out/f'{model}_{seed}.json'
 def valid():
  try:
   with f.open() as h:r=list(csv.DictReader(h))
   return json.loads(meta.read_text())==spec and len(r)==len(cs)*len(NOISE)*len(MASK) and {(int(v['seen']),float(v['noise']),float(v['mask'])) for v in r}==set(itertools.product(cs,NOISE,MASK)) and all(v['model']==model and int(v['seed'])==seed and math.isfinite(float(v['retrieval'])) and math.isfinite(float(v['mse'])) and int(v['bytes'])<=b for v in r)
  except (OSError,ValueError,KeyError):return False
 if valid():return f
 cmd=[sys.executable,'-u',str(HERE/'cifar100_new_baselines.py'),'--models',model,'--seeds',str(seed),'--memories',str(n),'--budget',str(b),'--split',split,'--checkpoints',*map(str,cs),'--noises',*map(str,NOISE),'--masks',*map(str,MASK),'--threads',str(a.threads),'--data',a.data,'--out',str(out)]
 for k,v in p.items():cmd.extend(['--'+k.replace('_','-'),str(v)])
 if a.cache:cmd.extend(['--cache',a.cache])
 if a.synthetic:cmd.append('--synthetic')
 print('RUN',model,seed,n,b,p,flush=True)
 if a.dry_run:return None
 out.mkdir(parents=True,exist_ok=True);meta.unlink(missing_ok=True)
 with (out/f'{model}_{seed}.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
 write(meta,spec)
 if not valid():raise RuntimeError(f'Invalid run: {f}')
 return f

def score(f,n):
 with f.open() as h:r=[v for v in csv.DictReader(h) if int(v['seen'])==n]
 return sum(float(v['retrieval']) for v in r)/len(r),sum(float(v['mse']) for v in r)/len(r)
def tune(a):
 root=Path(a.tuning); winners={};report=[]
 for model in SPACES:
  pool=candidates(model,25); ranked=[]
  for stage,seeds in [(1,[101])]:
   ranked=[]
   for p in pool:
    vals=[]
    for seed in seeds:
     f=execute(a,model,p,seed,root/model/digest(p),1000,262144,'dev',[1000]);
     if f:vals.append(score(f,1000))
    if vals:
     r=sum(v[0] for v in vals)/len(vals);m=sum(v[1] for v in vals)/len(vals);ranked.append((r,m,p));report.append(dict(model=model,stage=stage,retrieval=r,mse=m,params=p))
   if a.dry_run:break
   ranked.sort(key=lambda v:(-v[0],v[1]))
  if not a.dry_run:
   winners[model]=ranked[0][2];print('WINNER',model,ranked[0],flush=True);write(root/'ranking.json',report)
 if not a.dry_run:write(root/'selected.json',dict(params=winners,development_seeds=[101],synthetic=a.synthetic,data=str(Path(a.data).resolve()),cache=str(Path(a.cache or 'cache/cifar100_raw_16x16_rgb.pt').resolve()),engine=hashlib.sha256((HERE/'cifar100_new_baselines.py').read_bytes()).hexdigest()))
def final(a):
 selected=json.loads((Path(a.tuning)/'selected.json').read_text());assert selected['synthetic']==a.synthetic
 if selected['data']!=str(Path(a.data).resolve()) or selected['cache']!=str(Path(a.cache or 'cache/cifar100_raw_16x16_rgb.pt').resolve()):raise ValueError('Data/cache changed since tuning')
 if selected['engine']!=hashlib.sha256((HERE/'cifar100_new_baselines.py').read_bytes()).hexdigest():raise ValueError('Engine changed since tuning')
 root=Path(a.out);manifest=root/'selection.json'
 if manifest.exists() and json.loads(manifest.read_text())!=selected:raise ValueError('Selection changed; use new output folder')
 if not a.dry_run:write(manifest,selected)
 for model in SPACES:
  if model not in selected['params']:raise ValueError(f'Missing selected parameters: {model}')
  for seed in range(5):execute(a,model,selected['params'][model],seed,root/'reference',1000,262144,'test',checkpoints(1000))
 if not a.dry_run: summarize(root)
def summarize(root):
 import pandas as pd
 files=sorted((root/'reference').glob('*.csv'))
 if not files:return
 d=pd.concat([pd.read_csv(f) for f in files],ignore_index=True);d=d[d.seen==1000]
 g=d.groupby(['model','seed']);v=g[['retrieval','mse','forgetting']].mean();v['bytes']=g.bytes.max();v['query_ms']=g.query_seconds.sum()/g.queries.sum()*1000
 for name,sub in [('clean',d[(d.noise==0)&(d['mask']==0)]),('mask75',d[(d.noise==0)&(d['mask']==.75)]),('noise1',d[(d.noise==1)&(d['mask']==0)])]:
  for m in ['retrieval','mse']:v[name+'_'+m]=sub.groupby(['model','seed'])[m].mean()
 v.to_csv(root/'per_seed.csv');summary=v.groupby(level=0).agg(['mean','std','count']);summary.to_csv(root/'summary.csv');print(summary.round(4).to_string())
def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['tune','final']);p.add_argument('--tuning',default='results/article/cifar100_new_baselines_tuning_grid');p.add_argument('--out',default='results/article/cifar100_new_baselines_tuned_grid');p.add_argument('--threads',type=int,default=4);p.add_argument('--cache');p.add_argument('--data',default='data/cifar100');p.add_argument('--dry-run',action='store_true');p.add_argument('--synthetic',action='store_true');a=p.parse_args();
 protected=['results/article/cifar100','results/article/cifar100_tuning_grid','results/article/cifar100_tuned_grid','results/article/cifar100_tuned_full','results/article/cifar100_new_baselines_transfer','results/article/cifar100_new_baselines_tuned_full','results/omniglot']
 if any(Path(v).resolve().is_relative_to(Path(r).resolve()) for r in protected for v in (a.out,a.tuning)) or any(x.is_relative_to(y) for x,y in [(Path(a.out).resolve(),Path(a.tuning).resolve()),(Path(a.tuning).resolve(),Path(a.out).resolve())]):p.error('Do not overwrite original suite')
 (tune if a.mode=='tune' else final)(a)
if __name__=='__main__':main()
