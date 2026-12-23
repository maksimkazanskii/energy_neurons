import argparse,csv,sys,subprocess,shutil,os
from pathlib import Path
from plan import plan,NOISE,MASK,checkpoints

def complete(path,n,model,seed):
 try:
  with path.open() as f: rows=list(csv.DictReader(f))
  expected={(c,x,y) for c in checkpoints(n) for x in NOISE for y in MASK}
  actual={(int(r['seen']),float(r['noise']),float(r['mask'])) for r in rows}
  return len(rows)==len(expected) and actual==expected and all(r['model']==model and int(r['seed'])==seed for r in rows)
 except (OSError,ValueError,KeyError): return False

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',default='results/omniglot/suite');p.add_argument('--seeds',nargs='+',type=int,default=list(range(5)));p.add_argument('--threads',type=int,default=4);p.add_argument('--section',choices=['all','reference','steps','budget','capacity','units'],default='all');p.add_argument('--dry-run',action='store_true');p.add_argument('--force-models',nargs='+',default=[]);a=p.parse_args();root=Path(a.out);here=Path(__file__).resolve().parent
 for name,n,b,u,s,models in plan():
  if a.section!='all' and not name.startswith(a.section):continue
  out=root/name
  for seed in a.seeds:
   pending=[]
   for model in models:
    dst=out/f'{model}_{seed}.csv';ref=root/'reference'/dst.name
    if model in a.force_models:
     pending.append(model)
     continue
    if complete(dst,n,model,seed):continue
    if (n,b,u,s)==(1000,262144,16,8) and complete(ref,n,model,seed):
     print('Reuse',ref,'->',dst,flush=True)
     if not a.dry_run:out.mkdir(parents=True,exist_ok=True);shutil.copy2(ref,dst)
    else:pending.append(model)
   if not pending:continue
   cmd=[sys.executable,'-u',str(here/'omniglot_final.py'),'--models',*pending,'--seeds',str(seed),'--memories',str(n),'--budget',str(b),'--units',str(u),'--steps',str(s),'--dim','256','--split','test','--sigma','.30','--novelty','1.6666667','--gamma','1.2','--checkpoints',*map(str,checkpoints(n)),'--noises',*map(str,NOISE),'--masks',*map(str,MASK),'--threads',str(a.threads),'--out',str(out)]
   print('RUN',name,seed,pending,flush=True)
   if not a.dry_run:subprocess.run(cmd,check=True)
if __name__=='__main__':main()
