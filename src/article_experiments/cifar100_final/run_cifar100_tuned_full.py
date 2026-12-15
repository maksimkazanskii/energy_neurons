"""Run the original 320-run suite using the completed CIFAR-100 grid selection."""
import argparse, hashlib, json, shutil
from pathlib import Path
from plan import plan, checkpoints
from tune_cifar100 import BASE, SPACES, candidates, execute, write, HERE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection', default='results/article/cifar100_tuning_grid/selected.json')
    p.add_argument('--out', default='results/article/cifar100_tuned_full')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    p.add_argument('--section', choices=['all','reference','budget','capacity'], default='all')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    source = Path(a.selection).resolve()
    selected = json.loads(source.read_text())
    engine = hashlib.sha256((HERE/'cifar100_final.py').read_bytes()).hexdigest()
    if selected['engine'] != engine or selected['synthetic']:
        p.error('Selection must come from the unchanged real CIFAR-100 engine')
    if selected['development_seeds'] != [101] or not set(a.seeds) <= set(range(5)) or len(set(a.seeds)) != len(a.seeds):
        p.error('Expected development seed 101 and unique evaluation seeds 0–4')
    params = selected['params']
    if set(params) != set(SPACES):
        p.error('Selection must contain all eight tuned models')
    for model, hp in params.items():
        if hp not in candidates(model,25):
            p.error(f'Invalid grid selection for {model}: {hp}')
    a.data = selected['data']; a.cache = selected['cache']; a.synthetic = False
    root = Path(a.out).resolve()
    protected = [Path('results/article/cifar100').resolve(), source.parent, Path('results/article/cifar100_tuned_grid').resolve()]
    if any(root.is_relative_to(x) or x.is_relative_to(root) for x in protected):
        p.error('Use a separate output directory')
    spec = dict(selection=selected, base=BASE, plan=hashlib.sha256((HERE/'plan.py').read_bytes()).hexdigest(), untuned_ablation_policy='original_defaults')
    manifest = root/'selection.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != spec: p.error('Output manifest mismatch')
    elif root.exists() and any(root.iterdir()):
        p.error('Nonempty output directory without manifest')
    if not a.dry_run: write(manifest,spec)
    seen = {}; logical = 0; unique = 0
    for name,n,b,u,s,models in plan():
        if a.section != 'all' and not name.startswith(a.section): continue
        for model in models:
            hp = BASE | params.get(model,{})
            for seed in a.seeds:
                logical += 1
                key = (model,seed,n,b,tuple(sorted(hp.items())))
                dest = root/name
                if key in seen:
                    src = seen[key]
                    print('REUSE',src.name,'->',name,model,seed,flush=True)
                    if not a.dry_run:
                        dest.mkdir(parents=True,exist_ok=True)
                        for ext in ('csv','json'):
                            shutil.copy2(src/f'{model}_{seed}.{ext}',dest/f'{model}_{seed}.{ext}')
                    continue
                unique += 1
                print('EXPERIMENT',name,flush=True)
                execute(a,model,hp,seed,dest,n,b,'test',checkpoints(n))
                seen[key] = dest
    print(f'Logical runs: {logical}; distinct configurations: {unique}',flush=True)

if __name__ == '__main__': main()
