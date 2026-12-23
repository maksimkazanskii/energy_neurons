"""Run only the missing original Omniglot EN capacity/budget sweeps."""
import argparse
import hashlib
from pathlib import Path
import csv, itertools, json, math, subprocess, sys
HERE = Path(__file__).resolve().parent
NOISE = [0,.5,1,1.5,2,3]
MASK = [0,.5,.75,.9,.95]
BASE = dict(sigma=.30, novelty=1.6666667, gamma=1.2, steps=8, units=16)
def checkpoints(n):
    return [c for c in (100,250,500,750,1000,2000,5000,10000) if c<=n]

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
 if f.exists() and not meta.exists():
  raise RuntimeError(f"Existing CSV without provenance; move it aside before rerunning: {f}")
 out.mkdir(parents=True,exist_ok=True);meta.unlink(missing_ok=True)
 with (out/f'{model}_{seed}.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
 write(meta,spec)
 if not valid():raise RuntimeError(f'Invalid run: {f}')
 return f



MODELS = ('energy', 'energy_m', 'energy_n', 'energy_mn_nohebb')
EXPECTED_ENGINE = '23b2974d8d6b51322bfa67ef6332952cfb2a8ba393b6f4a8ee2cf835379f1677'

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='results/omniglot/suite')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--section', choices=['all','capacity','budget'], default='all')
    p.add_argument('--cache')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    a.synthetic = False
    engine = Path(__file__).resolve().with_name('omniglot_final.py')
    if hashlib.sha256(engine.read_bytes()).hexdigest() != EXPECTED_ENGINE:
        p.error('Engine differs from the verified original uploaded engine; check version before running.')
    if list(NOISE) != [0,.5,1,1.5,2,3] or list(MASK) != [0,.5,.75,.9,.95]:
        p.error('Corruption grid differs from original benchmark.')
    params = dict(sigma=.30, novelty=1.6666667, gamma=1.2, steps=8, units=16)
    if BASE != params:
        p.error('Unexpected baseline hyperparameters.')
    root = Path(a.out).resolve()
    specs = []
    if a.section in ('all','capacity'):
        specs += [(f'capacity_{n}',n,262144) for n in (2000,5000,10000)]
    if a.section in ('all','budget'):
        specs += [(f'budget_{b}',1000,b) for b in (65536,131072,524288)]
    jobs = [(name,n,b,m,seed) for name,n,b in specs for m in MODELS for seed in range(5)]
    print(f'Checking {len(jobs)} runs in {root}', flush=True)
    for i,(name,n,b,m,seed) in enumerate(jobs,1):
        print(f'[{i}/{len(jobs)}] {name} {m} seed={seed}',flush=True)
        execute(a,m,params,seed,root/name,n,b,'test',checkpoints(n))
    print('Dry run finished' if a.dry_run else 'All requested runs complete',flush=True)

if __name__ == '__main__':
    main()
