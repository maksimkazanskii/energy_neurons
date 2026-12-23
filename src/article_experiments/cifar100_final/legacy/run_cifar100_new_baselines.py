import argparse,csv,sys,subprocess,shutil,os
from pathlib import Path
from plan import plan,NOISE,MASK,checkpoints

def complete(path,n,model,seed):
 try:
  with path.open() as f: rows=list(csv.DictReader(f))
  expected={(c,x,y) for c in checkpoints(n) for x in NOISE for y in MASK}
  actual={(int(r['seen']),float(r['noise']),float(r['mask'])) for r in rows}
  return len(rows)==len(expected) and actual==expected and all(r['model']==model and int(r['seed'])==seed and all(math.isfinite(float(r[k])) for k in ('retrieval','mse','forgetting','bytes','update_seconds','query_seconds','queries')) and 0<=float(r['retrieval'])<=1 and 0<=float(r['forgetting'])<=1 and float(r['mse'])>=0 for r in rows)
 except (OSError,ValueError,KeyError): return False

import json, hashlib, math
HERE=Path(__file__).resolve().parent
BASE=dict(sigma=.30,novelty=1.6666667,gamma=1.2,steps=8,units=16)
TUNED={'local_hopfield':{'sigma','steps'},'fkm':{'sigma','steps'}}
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--selection',default='results/article/omniblot_baselines/tuning/selected.json')
 p.add_argument('--out',default='results/article/cifar100_new_baselines_transfer')
 p.add_argument('--threads',type=int,default=4)
 p.add_argument('--cache',default=None)
 p.add_argument('--seeds',nargs='+',type=int,default=list(range(5)))
 p.add_argument('--section',choices=['all','reference','budget','capacity'],default='all')
 p.add_argument('--dry-run',action='store_true')
 p.add_argument('--synthetic',action='store_true')
 a=p.parse_args()
 selected=json.loads(Path(a.selection).read_text())
 if selected.get('synthetic'):raise ValueError('Synthetic tuning selection is not allowed')
 params=selected['params']
 for model,keys in TUNED.items():
  if model not in params or not keys<=params[model].keys():raise ValueError(f'Missing tuned parameters: {model}')
  if set(params[model])-set(BASE)-keys:raise ValueError(f'Unexpected parameters: {model}')
  for k,v in params[model].items():
   if not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0:raise ValueError(f'Invalid parameter {model}: {k}')
 root=Path(a.out)
 if root.resolve() in {Path('results/article/cifar100').resolve(),Path('results/article/cifar100_tuned_full').resolve()}:raise ValueError('Use a separate output directory for the new baselines')
 if len(set(a.seeds))!=len(a.seeds) or not set(a.seeds)<=set(range(5)):raise ValueError('Use distinct evaluation seeds 0–4')
 spec=dict(dataset='CIFAR100-train-raw-RGB16-HWC',dim=768,selection=selected,base=BASE,synthetic=a.synthetic,cache=str(Path(a.cache).resolve()) if a.cache else 'default',engine=hashlib.sha256((HERE/'cifar100_new_baselines.py').read_bytes()).hexdigest(),plan=hashlib.sha256((HERE/'plan.py').read_bytes()).hexdigest())
 manifest=root/'selection.json'
 if manifest.exists() and json.loads(manifest.read_text())!=spec:raise ValueError('Configuration changed; use a new output folder')
 if not a.dry_run:
  if not manifest.exists() and root.exists() and any(root.iterdir()):raise ValueError('Output folder is not empty and has no manifest')
  root.mkdir(parents=True,exist_ok=True);manifest.write_text(json.dumps(spec,indent=2,sort_keys=True))
 for name,n,b,u,s,models in plan():
  if a.section!='all' and not name.startswith(a.section):continue
  for model in TUNED:
   hp=BASE|params.get(model,{})
   for seed in a.seeds:
    dest=root/name/f'{model}_{seed}.csv'
    if complete(dest,n,model,seed):continue
    ref=root/'reference'/dest.name
    if name!='reference' and (n,b,u,s)==(1000,262144,16,8) and complete(ref,n,model,seed):
     print('Reuse',ref,'->',dest,flush=True)
     if not a.dry_run:dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ref,dest)
     continue
    cmd=[sys.executable,'-u',str(HERE/'cifar100_new_baselines.py'),'--models',model,'--seeds',str(seed),'--memories',str(n),'--budget',str(b),'--dim','768','--split','test','--checkpoints',*map(str,checkpoints(n)),'--noises',*map(str,NOISE),'--masks',*map(str,MASK),'--threads',str(a.threads),'--out',str(dest.parent)]
    for k,v in hp.items():cmd.extend(['--'+k.replace('_','-'),str(v)])
    if a.cache:cmd.extend(['--cache',a.cache])
    if a.synthetic:cmd.append('--synthetic')
    print('RUN',name,model,seed,hp,flush=True)
    if not a.dry_run:
     dest.parent.mkdir(parents=True,exist_ok=True)
     with dest.with_suffix('.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
     if not complete(dest,n,model,seed):raise RuntimeError(f'Incomplete run: {dest}')
if __name__=='__main__':main()
