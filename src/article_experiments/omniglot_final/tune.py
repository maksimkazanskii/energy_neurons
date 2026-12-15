"""Resumable, deterministic two-stage tuning and frozen final evaluation."""
import argparse,csv,hashlib,itertools,json,math,random,subprocess,sys
from pathlib import Path
from plan import plan,NOISE,MASK,checkpoints
HERE=Path(__file__).resolve().parent
BASE=dict(sigma=.30,novelty=1.6666667,gamma=1.2,steps=8,units=16)
SPACES={
'ae':dict(lr=[.001,.003,.01,.03,.1],ae_updates=[1,2,4,8,16]),
'ae_replay':dict(lr=[.001,.003,.01,.03,.1],ae_updates=[1,2,4,8,16]),
'knn':dict(neighbors=[1,3,5,10,20],sigma=[.05,.1,.2,.3,.6]),
'hopfield_iter':dict(sigma=[.05,.1,.2,.3,.6],steps=[1,4,8,16,32])}
def candidates(model,limit):
 space=SPACES[model]; keys=list(space)
 return [BASE|dict(zip(keys,v)) for v in itertools.product(*(space[k] for k in keys))][:limit]
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()[:16]
def write(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True));tmp.replace(path)
def execute(a,model,p,seed,out,n,b,split,cs):
 spec=dict(model=model,params=p,seed=seed,n=n,budget=b,split=split,checkpoints=cs,engine=hashlib.sha256((HERE/'omniglot_final.py').read_bytes()).hexdigest(),cache=str(Path(a.cache).resolve()) if a.cache else 'default',synthetic=a.synthetic)
 f=out/f'{model}_{seed}.csv';meta=out/f'{model}_{seed}.json'
 def valid():
  try:
   with f.open() as h:r=list(csv.DictReader(h))
   return json.loads(meta.read_text())==spec and len(r)==len(cs)*len(NOISE)*len(MASK) and {(int(v['seen']),float(v['noise']),float(v['mask'])) for v in r}==set(itertools.product(cs,NOISE,MASK)) and all(v['model']==model and int(v['seed'])==seed and math.isfinite(float(v['retrieval'])) and math.isfinite(float(v['mse'])) and int(v['bytes'])<=b for v in r)
  except (OSError,ValueError,KeyError):return False
 if valid():return f
 cmd=[sys.executable,'-u',str(HERE/'omniglot_final.py'),'--models',model,'--seeds',str(seed),'--memories',str(n),'--budget',str(b),'--split',split,'--checkpoints',*map(str,cs),'--noises',*map(str,NOISE),'--masks',*map(str,MASK),'--threads',str(a.threads),'--out',str(out)]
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
  pool=candidates(model,a.trials); ranked=[]
  for stage,seeds in [(1,[101]),(2,[101,102,103])]:
   ranked=[]
   for p in pool:
    vals=[]
    for seed in seeds:
     f=execute(a,model,p,seed,root/model/digest(p),1000,262144,'dev',[1000]);
     if f:vals.append(score(f,1000))
    if vals:
     r=sum(v[0] for v in vals)/len(vals);m=sum(v[1] for v in vals)/len(vals);ranked.append((r,m,p));report.append(dict(model=model,stage=stage,retrieval=r,mse=m,params=p))
   if a.dry_run:break
   ranked.sort(key=lambda v:(-v[0],v[1]));pool=[v[2] for v in ranked[:a.finalists]]
  if not a.dry_run:
   winners[model]=ranked[0][2];print('WINNER',model,ranked[0],flush=True);write(root/'ranking.json',report)
 if not a.dry_run:write(root/'selected.json',dict(params=winners,development_seeds=[101,102,103],synthetic=a.synthetic,engine=hashlib.sha256((HERE/'omniglot_final.py').read_bytes()).hexdigest()))
def final(a):
 selected=json.loads((Path(a.tuning)/'selected.json').read_text());assert selected['synthetic']==a.synthetic
 if selected['engine']!=hashlib.sha256((HERE/'omniglot_final.py').read_bytes()).hexdigest():raise ValueError('Engine changed since tuning')
 root=Path(a.out);manifest=root/'selection.json'
 if manifest.exists() and json.loads(manifest.read_text())!=selected:raise ValueError('Selection changed; use new output folder')
 if not a.dry_run:write(manifest,selected)
 for name,n,b,u,s,models in plan():
  if a.section!='all' and not name.startswith(a.section):continue
  for model in models:
   if model not in SPACES:continue
   family='energy_mn' if model.startswith('energy') else model
   p=BASE|selected['params'].get(family,{})
   if name.startswith('steps'):p['steps']=s
   if name.startswith('units'):p['units']=u
   for seed in range(5):execute(a,model,p,seed,root/name,n,b,'test',checkpoints(n))
def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['tune','final']);p.add_argument('--tuning',default='results/omniglot/baseline_tuning_v1');p.add_argument('--out',default='results/omniglot/baseline_tuned_v1');p.add_argument('--threads',type=int,default=4);p.add_argument('--trials',type=int,default=25);p.add_argument('--finalists',type=int,default=3);p.add_argument('--cache');p.add_argument('--section',choices=['all','reference','steps','budget','capacity','units'],default='all');p.add_argument('--dry-run',action='store_true');p.add_argument('--synthetic',action='store_true');a=p.parse_args();
 if not 1<=a.trials<=25 or not 1<=a.finalists<=a.trials:p.error('Invalid search sizes')
 if any(Path(v).resolve()==Path('results/omniglot/suite').resolve() for v in (a.out,a.tuning)) or Path(a.out).resolve()==Path(a.tuning).resolve():p.error('Do not overwrite original suite')
 (tune if a.mode=='tune' else final)(a)
if __name__=='__main__':main()
