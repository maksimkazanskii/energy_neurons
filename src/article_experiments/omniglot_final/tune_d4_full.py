import argparse,csv,hashlib,itertools,json,math,subprocess,sys
from pathlib import Path
BASE=dict(sigma=.30,novelty=1.6666667,gamma=1.2,steps=8,units=16)
S=[.05,.1,.2,.3,.6]
SPACES={**{m:dict(sigma=S,novelty=[.5,1,1.6666667,2.5,4]) for m in ('rbf','local_rbf','energy','energy_m','energy_n','energy_mn','energy_mn_nohebb')},**{m:dict(sigma=S,steps=[1,4,8,16,32]) for m in ('hopfield_iter','local_hopfield','fkm')},**{m:dict(lr=[.001,.003,.01,.03,.1],ae_updates=[1,2,4,8,16]) for m in ('ae','ae_replay')},'knn':dict(neighbors=[1,3,5,10,20],sigma=S)}
NOISE=[0,.5,1,1.5,2,3]; MASK=[0,.5,.75,.9,.95]
def write(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,sort_keys=True));t.replace(p)
def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['omniglot','cifar100'],required=True);p.add_argument('--engine',type=Path,required=True);p.add_argument('--new-baselines-engine',type=Path);p.add_argument('--out',type=Path,default=Path('results/article/d4_full'));p.add_argument('--threads',type=int,default=4);p.add_argument('--finalists',type=int,default=3);p.add_argument('--dry-run',action='store_true');p.add_argument('--cache');a=p.parse_args()
 if not 1<=a.finalists<=25:p.error('finalists must be 1..25')
 root=a.out/a.dataset/'tuning'; winners={}; report=[]
 for model,space in SPACES.items():
  engine=(a.new_baselines_engine if model in ('fkm','local_hopfield') and a.new_baselines_engine else a.engine).resolve(); engine_hash=hashlib.sha256(engine.read_bytes()).hexdigest()
  def run(params,seed):
   spec=dict(engine=engine_hash,model=model,params=params,seed=seed,n=5000,budget=262144,split='dev',dataset=a.dataset,cache=a.cache,eval_limit=500,threads=a.threads)
   key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:20]; folder=root/model/key; f=folder/f'{model}_{seed}.csv'; meta=folder/'spec.json'
   def read():
    try:
     if json.loads(meta.read_text())!=spec:return None
     with f.open() as h:r=list(csv.DictReader(h))
     if len(r)!=30 or {(float(v['noise']),float(v['mask'])) for v in r}!=set(itertools.product(NOISE,MASK)):return None
     if not all(int(v['seen'])==5000 and v['model']==model and int(v['seed'])==seed and 0<=int(v['bytes'])<=262144 and 0<=float(v['retrieval'])<=1 and math.isfinite(float(v['mse'])) for v in r):return None
     return tuple(sum(float(v[k]) for v in r)/30 for k in ('retrieval','mse'))
    except (OSError,ValueError,KeyError):return None
   result=read()
   if result is not None:return result
   cmd=[sys.executable,'-u',str(engine),'--models',model,'--seeds',str(seed),'--memories','5000','--budget','262144','--split','dev','--checkpoints','5000','--eval-limit','500','--noises',*map(str,NOISE),'--masks',*map(str,MASK),'--threads',str(a.threads),'--out',str(folder)]
   for k,v in params.items():cmd+=['--'+k.replace('_','-'),str(v)]
   if a.cache:cmd+=['--cache',a.cache]
   print('RUN',a.dataset,model,seed,params,flush=True)
   if a.dry_run:return (0,0)
   folder.mkdir(parents=True,exist_ok=True);meta.unlink(missing_ok=True)
   with (folder/'run.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
   write(meta,spec);result=read()
   if result is None:raise RuntimeError(f'Invalid result {f}')
   return result
  pool=[BASE|dict(zip(space,v)) for v in itertools.product(*space.values())]
  for stage,seeds in [(1,[101]),(2,[101,102,103])]:
   ranked=[]
   for params in pool:
    vals=[run(params,s) for s in seeds];acc=sum(v[0] for v in vals)/len(vals);mse=sum(v[1] for v in vals)/len(vals);ranked.append((acc,mse,params));report.append(dict(model=model,stage=stage,retrieval=acc,mse=mse,params=params))
   ranked.sort(key=lambda v:(-v[0],v[1]));pool=[v[2] for v in ranked[:a.finalists]]
   if not a.dry_run:write(root/'ranking.json',report)
  winners[model]=ranked[0][2];print('WINNER',model,ranked[0],flush=True)
 if not a.dry_run:write(root/'selected.json',dict(params=winners,n=5000,budget=262144,development_seeds=[101,102,103],objective='mean retrieval',eval_limit=500))
if __name__=='__main__':main()
