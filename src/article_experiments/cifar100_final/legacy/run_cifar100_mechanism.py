"""Frozen CIFAR-100 localization and relaxation sweeps; run from repo root."""
import argparse, json, hashlib, shutil, csv, itertools, math
from pathlib import Path
import tune_cifar100 as original
import tune_cifar100_new_baselines as new
from plan import checkpoints, NOISE, MASK

EN=['energy','energy_m','energy_n','energy_mn','energy_mn_nohebb']
BASE=original.BASE

def main():
    p=argparse.ArgumentParser(description=__doc__)
    prefix=Path('results/article/cifar100_add_baselines')
    p.add_argument('--reference',type=Path,default=prefix/'cifar100_tuned_full')
    p.add_argument('--new-reference',type=Path,default=prefix/'cifar100_new_baselines_tuned_full')
    p.add_argument('--new-selection',type=Path,default=prefix/'cifar100_new_baselines_tuning_grid/selected.json')
    p.add_argument('--out',type=Path,default=Path('results/article/mechanism_ablations/cifar100'))
    p.add_argument('--new-out',type=Path,default=Path('results/article/mechanism_ablations/cifar100_local_hopfield'))
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args(); cs=checkpoints(1000)
    manifest=json.loads((a.reference/'selection.json').read_text())
    selections=[manifest['selection'],json.loads(a.new_selection.read_text())]
    if manifest['base']!=BASE or manifest.get('untuned_ablation_policy')!='original_defaults' or new.BASE!=BASE: p.error('Unexpected base configuration')
    engines=[original.HERE/'cifar100_final.py',new.HERE/'cifar100_new_baselines.py']
    roots=[a.reference,a.new_reference]; outs=[a.out,a.new_out]; modules=[original,new]
    if any(x.resolve().is_relative_to(y.resolve()) or y.resolve().is_relative_to(x.resolve()) for x in outs for y in roots) or outs[0].resolve()==outs[1].resolve(): p.error('Use separate output folders')
    for i,(sel,engine,mod,out) in enumerate(zip(selections,engines,modules,outs)):
        if sel['engine']!=hashlib.sha256(engine.read_bytes()).hexdigest() or sel['synthetic'] or sel['development_seeds']!=[101]: p.error(f'Engine or selection mismatch: {engine}')
        if set(sel['params'])!=set(mod.SPACES) or any(hp not in mod.candidates(m,25) for m,hp in sel['params'].items()): p.error('Invalid frozen grid selection')
        if not Path(sel['data']).exists() or not Path(sel['cache']).is_file(): p.error('Data/cache unavailable')
        spec=dict(selection=sel,base=BASE,sweep='mechanism-v1',threads=a.threads)
        f=out/'selection.json'
        if f.exists() and json.loads(f.read_text())!=spec: p.error(f'Output manifest mismatch: {out}')
        if not f.exists() and out.exists() and any(out.iterdir()): p.error(f'Nonempty output without manifest: {out}')
    if any(selections[0][k]!=selections[1][k] for k in ('data','cache')): p.error('Dataset/cache mismatch')
    for sel,out in zip(selections,outs):
        if not a.dry_run: original.write(out/'selection.json',dict(selection=sel,base=BASE,sweep='mechanism-v1',threads=a.threads))
    jobs=[('units',x,m) for x in (1,4,16,64) for m in ['local_rbf','local_hopfield']+EN]+[('steps',x,m) for x in (1,4,8,16,32) for m in ['local_hopfield']+EN]
    seen={}; reused=0; executed=0
    for kind,x,m in jobs:
        i=int(m=='local_hopfield'); sel=selections[i]; mod=modules[i]; a.data=sel['data']; a.cache=sel['cache']; a.synthetic=False
        frozen=BASE|sel['params'].get(m,{})
        hp=frozen|{kind:x}; dest=outs[i]/f'{kind}_{x}'
        for seed in range(5):
            name=f'{m}_{seed}'; key=(m,seed,tuple(sorted(hp.items())))
            expected=dict(model=m,params=hp,seed=seed,n=1000,budget=262144,split='test',checkpoints=cs,engine=sel['engine'],cache=str(Path(a.cache).resolve()),synthetic=False,data=str(Path(a.data).resolve()))
            def valid(root):
                try:
                    if json.loads((root/(name+'.json')).read_text())!=expected:return False
                    with (root/(name+'.csv')).open() as f: rows=list(csv.DictReader(f))
                    return len(rows)==len(cs)*len(NOISE)*len(MASK) and {(int(r['seen']),float(r['noise']),float(r['mask'])) for r in rows}==set(itertools.product(cs,NOISE,MASK)) and all(r['model']==m and int(r['seed'])==seed and int(r['bytes'])<=262144 and all(math.isfinite(float(r[k])) for k in ('retrieval','mse','forgetting','update_seconds','query_seconds','queries')) for r in rows)
                except (OSError,ValueError,KeyError):return False
            src=next((r for r in [dest,roots[i]/'reference',seen.get(key)] if r is not None and valid(r)),None)
            if src is None and a.dry_run and key in seen: src=seen[key]
            if src is not None:
                reused+=1; print('REUSE',src,'->',dest,name,flush=True)
                if not a.dry_run and src!=dest:
                    dest.mkdir(parents=True,exist_ok=True)
                    for ext in ('.csv','.json'): shutil.copy2(src/(name+ext),dest/(name+ext))
            else:
                executed+=1; mod.execute(a,m,hp,seed,dest,1000,262144,'test',cs)
            seen[key]=dest
    print(f'Logical runs: {len(jobs)*5}; reused: {reused}; new runs: {executed}',flush=True)
if __name__=='__main__':main()
