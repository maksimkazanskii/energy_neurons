import csv, hashlib, json, math, statistics, subprocess, sys
from pathlib import Path
from plan import NOISE, MASK, checkpoints

here = Path(__file__).resolve().parent
out = Path('results/temp/d4/verified_missing')
out.mkdir(parents=True, exist_ok=True)
groups = [
 ('transfer','article/cifar100','energy energy_m energy_n energy_mn_nohebb ae'),
 ('tuned','article/cifar100_add_baselines/cifar100_tuned_full','ae'),
 ('omniglot','omniglot/suite','ae')]
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path, model, seed, n):
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if int(r['seen'])==n]
    data = {(float(r['noise']),float(r['mask'])):r for r in rows}
    if len(rows)!=30 or set(data)!={(x,y) for x in NOISE for y in MASK}:
        raise ValueError(f'Incomplete conditions at {n} in {path}')
    for r in rows:
        if r['model']!=model or int(r['seed'])!=seed or int(r['bytes'])>262144:
            raise ValueError(f'Unexpected model, seed or budget in {path}')
        if not all(math.isfinite(float(r[k])) for k in ('retrieval','forgetting','mse')):
            raise ValueError(f'Nonfinite score in {path}')
    return data

def compute(group, folder, model):
    root = Path('results')/folder
    omni = group=='omniglot'
    engine = here/('omni.py' if omni else 'cifar.py')
    hp = dict(sigma=.3, novelty=1.6666667, gamma=1.2, steps=8, units=16)
    cache = Path('cache/omniglot_raw_16x16.pt' if omni else 'cache/cifar100_raw_16x16_rgb.pt')
    if not omni:
        manifest = json.loads((root/'selection.json').read_text())
        s = manifest['selection']
        meta = manifest if group=='transfer' else s
        if meta['engine']!=digest(engine) or s.get('synthetic') or manifest.get('synthetic'):
            raise ValueError('Engine or dataset mismatch')
        if manifest.get('plan',digest(here/'plan.py'))!=digest(here/'plan.py'):
            raise ValueError('Plan mismatch')
        hp = dict(manifest['base'])
        hp.update(s['params'][model] if model=='ae' else s['params'].get(model,{}))
        if group=='tuned' and s.get('cache'):
            cache = Path(s['cache'])
    if not cache.is_file():
        raise FileNotFoundError(cache)
    print(group,model,hp,flush=True)
    spec = dict(hp=hp,engine=digest(engine),cache=digest(cache),plan=digest(here/'plan.py'))
    folder = out/group/model/hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'settings.json').write_text(json.dumps(spec,indent=2))
    vals=[]
    for seed in range(5):
        name=f'{model}_{seed}.csv'
        ref=read(root/'reference'/name,model,seed,1000)
        for n in ([1000,5000] if seed==0 else [5000]):
            dest=folder/str(n)
            dest.mkdir(exist_ok=True)
            file=dest/name
            if not file.exists():
                cmd=[sys.executable,'-u',engine,'--models',model,'--seeds',seed,
                     '--split','test','--dim',256 if omni else 768,'--budget',262144,
                     '--memories',n,'--checkpoints',*checkpoints(n),'--noises',*NOISE,
                     '--masks',*MASK,'--threads',4,'--cache',cache,'--out',dest]
                for k,v in hp.items():
                    cmd.extend(['--'+k.replace('_','-'),v])
                log=dest/f'{model}_{seed}.log'
                print('Running',file,flush=True)
                with log.open('w') as f:
                    if subprocess.call(list(map(str,cmd)),stdout=f,stderr=subprocess.STDOUT):
                        raise RuntimeError(f'See {log}')
            check=read(file,model,seed,1000)
            for key,r in ref.items():
                for k in ('retrieval','mse','forgetting','bytes','queries'):
                    if not math.isclose(float(r[k]),float(check[key][k]),abs_tol=1e-6,rel_tol=0):
                        raise ValueError(f'{file} at 1000 {key} {k}: expected {r[k]}, got {check[key][k]}')
        rows=read(file,model,seed,5000).values()
        vals.append([scale*statistics.mean(float(r[k]) for r in rows)
                     for k,scale in [('retrieval',100),('mse',1),('forgetting',100)]])
    return [group,model,5,*[v for col in zip(*vals) for v in (statistics.mean(col),statistics.stdev(col))]]

failed=[]
with (out/'summary.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow('Group Model Seeds Acc Acc_SD MSE MSE_SD F F_SD'.split())
    for group,folder,models in groups:
        for model in models.split():
            try:
                row=compute(group,folder,model)
                writer.writerow(row)
                f.flush()
                print('Verified',row,flush=True)
            except Exception as exc:
                failed.append((group,model))
                print('Excluded',group,model,repr(exc),flush=True)
print(out/'summary.csv')
if failed:
    sys.exit(f'Incomplete: {failed}')
