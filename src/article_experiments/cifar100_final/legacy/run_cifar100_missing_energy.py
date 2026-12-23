"""Extend the original tuned CIFAR-100 suite with missing EN sweeps."""
import argparse
import hashlib
import json
from pathlib import Path
from tune_cifar100 import BASE, HERE, execute, candidates
from plan import checkpoints


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default='results/article/cifar100_add_baselines/cifar100_tuned_full')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--section', choices=['all', 'capacity', 'budget'], default='all')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    root = Path(a.out).resolve()
    manifest = json.loads((root / 'selection.json').read_text())
    selected = manifest['selection']
    engine = hashlib.sha256((HERE / 'cifar100_final.py').read_bytes()).hexdigest()
    if selected['engine'] != engine or selected['synthetic'] or manifest['base'] != BASE:
        p.error('Original engine or base configuration mismatch; no runs started')
    if manifest.get('untuned_ablation_policy') != 'original_defaults':
        p.error('Unexpected ablation policy')
    if selected['development_seeds'] != [101]:
        p.error('Unexpected development seeds')
    a.data, a.cache, a.synthetic = selected['data'], selected['cache'], False
    if not Path(a.data).exists() or not Path(a.cache).is_file():
        p.error('Original data/cache path unavailable')
    models = ['energy', 'energy_m', 'energy_n', 'energy_mn_nohebb']
    params = selected['params']
    if params.get('energy_mn_nohebb') not in candidates('energy_mn_nohebb', 25):
        p.error('Invalid or missing frozen EN-MN-NoHebb selection')
    if any(m in params for m in models[:3]):
        p.error('Unexpected tuning of original ablation models')
    jobs = []
    if a.section in ('all', 'capacity'):
        jobs += [(f'capacity_{n}', n, 262144) for n in (2000, 5000, 10000)]
    if a.section in ('all', 'budget'):
        jobs += [(f'budget_{b}', 1000, b) for b in (65536, 131072, 524288)]
    total = len(jobs)*len(models)*5
    print(f'Checking {total} runs in {root}', flush=True)
    i = 0
    for name, n, b in jobs:
        for model in models:
            hp = BASE | params.get(model, {})
            for seed in range(5):
                i += 1
                print(f'[{i}/{total}] {name} {model} seed={seed}', flush=True)
                execute(a, model, hp, seed, root/name, n, b, 'test', checkpoints(n))
    print('Dry run finished' if a.dry_run else 'All requested runs validated', flush=True)


if __name__ == '__main__':
    main()
