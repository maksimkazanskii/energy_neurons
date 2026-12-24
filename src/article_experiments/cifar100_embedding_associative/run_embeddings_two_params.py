#!/usr/bin/env python3
"""Resume the existing gallery-free CIFAR-100 experiment with EN-only tuning.

Place next to the ORIGINAL run_embeddings.py, memory_engine.py and
run_embeddings_sweeps.py. Do not edit or replace those files: their hashes
are part of the frozen protocol/cache metadata.

Tune only EN variants: sigma and novelty, gamma fixed at 0.3.
Keep all existing baseline winners, cached results and the frozen protocol.
The optional sweeps command evaluates only EN variants using the original
capacity/budget/units/depth plan and normal cache validation.
"""
import argparse
import json
from pathlib import Path

import run_embeddings as core
import run_embeddings_sweeps as sweeps

EN_MODELS = ('energy', 'energy_m', 'energy_n', 'energy_mn',
             'energy_mn_nohebb')
SIGMAS = [0.05, 0.1, 0.2, 0.3, 0.6]
NOVELTIES = [0.25, 0.5, 1.0, 2.0, 4.0]
GAMMA = 0.3
BASELINES = set(core.MODELS) - set(EN_MODELS) - {'identity', 'mean'}


def restrict_grid():
    # In-memory change only. Preserve original code hashes and all other grids.
    # Keep gamma explicitly in params to reuse the existing cached directories.
    for model in EN_MODELS:
        core.SPACES[model] = dict(sigma=SIGMAS, novelty=NOVELTIES, gamma=[GAMMA])


def validate_baselines(a):
    path = a.root / 'tuning' / 'selected.json'
    if not path.is_file():
        raise ValueError(f'No previous tuning selection found: {path}')
    selected = json.loads(path.read_text())
    spec = core.experiment_spec(a)
    if selected['spec'] != spec:
        raise ValueError('Previous selection does not match the original experiment. '
                         'Use the same original files, options and results root.')
    missing = BASELINES - set(selected['params'])
    if missing:
        raise ValueError(f'Baseline winners not yet saved: {sorted(missing)}. '
                         'No baseline jobs will be started by this runner.')
    dev_hashes = {str(s): core.sha(core.cache_path(a, s, 'dev'))
                  for s in core.SEEDS}
    if selected.get('development_cache_sha') != dev_hashes:
        raise ValueError('Development cache hashes changed; refusing to write results.')
    for model in sorted(BASELINES):
        hp = selected['params'][model]
        if hp not in core.grid(model):
            raise ValueError(f'Invalid saved baseline parameters: {model}')
        folder = a.root / 'tuning' / model / core.digest(hp)
        for seed in core.SEEDS:
            spec_run = dict(experiment=spec, model=model, params=hp,
                            seed=seed, split='dev', checkpoints=[a.memories],
                            cache_sha=dev_hashes[str(seed)])
            f = folder / f'{model}_{seed}.csv'
            if not sweeps.valid(f, spec_run):
                raise ValueError(f'Invalid/incomplete saved baseline result: {f}. '
                                 'No baseline jobs will be started.')
    print(f'Validated {len(BASELINES)} existing baseline winners; '
          'baseline results will remain untouched.', flush=True)
    return selected


def tune(a):
    # The original evaluator freezes this manifest before final evaluation.
    # Never silently invalidate it or overwrite already-frozen choices.
    if (a.root / 'selection.json').exists():
        raise ValueError('Final selection is already frozen in selection.json. '
                         'Refusing to change parameters in this result root.')
    previous = validate_baselines(a)
    baseline_params = {m: previous['params'][m] for m in BASELINES}
    print('EN-only tuning: gamma=0.3, sigma x novelty = 25 candidates/model.',
          flush=True)
    print(f'Selected models: {", ".join(a.models)}', flush=True)
    print('Initial seed 101, top 3 finalists reevaluated on seeds 101/102/103; '
          'rank by recovery (descending), then MSE (ascending).', flush=True)
    # Original tune() merges winners into selected.json, checks metadata and
    # resumes cached p={sigma,novelty,gamma} results automatically.
    core.tune(a)
    current = json.loads((a.root / 'tuning' / 'selected.json').read_text())
    if {m: current['params'][m] for m in BASELINES} != baseline_params:
        raise RuntimeError('Unexpected baseline selection change')
    for model in a.models:
        validate_en_ranking(a, model, current)
    print('EN tuning complete. Baseline selections preserved.', flush=True)


def validate_en_ranking(a, model, selected):
    ranking = json.loads((a.root / 'tuning' / model / 'ranking.json').read_text())
    points = [p for _, _, p in ranking['stage1']]
    expected = core.grid(model)
    if (len(points) != len(expected)
            or {core.digest(p) for p in points} != {core.digest(p) for p in expected}):
        raise ValueError(f'{model}: incomplete or non-gamma-0.3 tuning grid. '
                         'Finish EN-only tuning before final sweeps.')
    finalists = ranking['finalists']
    if (len(finalists) != a.finalists
            or any(p not in expected for _, _, p in finalists)
            or finalists[0][2] != selected['params'].get(model)):
        raise ValueError(f'{model}: invalid finalist selection.')


def en_plan(models):
    for name, kind, n, b, override, original_models in sweeps.plan():
        chosen = [m for m in original_models if m in models]
        if chosen:
            yield name, kind, n, b, override, chosen


def jobs_for(a):
    return [v for v in en_plan(a.models)
            if a.section == 'all' or v[1] == a.section
            or (a.section == 'mechanism' and v[1] in ('units', 'steps'))]


def run_sweeps(a):
    selected = validate_baselines(a)
    # Require all five EN variants to be tuned with the fixed grid before
    # freezing the common selection (even when running only a subset).
    for model in EN_MODELS:
        validate_en_ranking(a, model, selected)
    sweeps.selection(a)  # Original full provenance checks, no writes yet.
    jobs = jobs_for(a)
    # Narrow only the execution plan; leave core.MODELS unchanged so final
    # selection validation continues to require the completed baselines.
    original_configurations = sweeps.configurations
    sweeps.configurations = lambda section: jobs
    try:
        sweeps.run(a)
    finally:
        sweeps.configurations = original_configurations
    print('EN-only sweeps finished. Existing baseline outputs were not rerun.',
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['tune', 'sweeps', 'plan'])
    parser.add_argument('--root', type=Path, default=core.DEFAULT_ROOT)
    parser.add_argument('--data', default='data/cifar100')
    parser.add_argument('--models', nargs='+', choices=EN_MODELS, default=list(EN_MODELS))
    parser.add_argument('--section', choices=['all', 'reference', 'capacity', 'budget',
                                              'mechanism', 'units', 'steps'], default='all')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--image-size', type=int, default=128)
    parser.add_argument('--eval-limit', type=int, default=500)
    parser.add_argument('--eval-batch', type=int, default=16)
    parser.add_argument('--extract-batch', type=int, default=64)
    parser.add_argument('--finalists', type=int, choices=[3], default=3)
    a = parser.parse_args()
    a.dim, a.memories, a.budget = 512, 5000, 262144
    a.synthetic = False
    a.cache_hashes = {}
    if len(set(a.models)) != len(a.models):
        parser.error('Duplicate model names')
    if 'embeddings_gallery_free_raw' not in a.root.name or 'synthetic' in a.root.name:
        parser.error('Use the original real gallery-free result root')
    if min(a.threads, a.eval_limit, a.eval_batch, a.extract_batch) <= 0 or a.image_size < 32:
        parser.error('Invalid options')

    restrict_grid()
    if a.mode == 'plan':
        n_tune = len(a.models) * (len(SIGMAS) * len(NOVELTIES) + a.finalists * (len(core.SEEDS)-1))
        print(f'Fixed gamma: {GAMMA}; {len(SIGMAS)} x {len(NOVELTIES)} initial configurations/model')
        print(f'Tuning: {n_tune} logical runs before cache reuse.')
        n_sweeps = 0
        for name, kind, n, b, override, models in jobs_for(a):
            count = len(models) * len(core.FINAL_SEEDS)
            n_sweeps += count
            print(f'{name:16s} N={n:5d} B={b//1024:3d} KiB override={str(override):16s} models={len(models)} runs={count}')
        print(f'EN-only final sweeps: {n_sweeps} logical runs before cache reuse.')
        return

    import torch
    torch.set_num_threads(a.threads)
    torch.manual_seed(42)
    core.load_protocol(a)
    if a.mode == 'tune':
        tune(a)
    else:
        run_sweeps(a)


if __name__ == '__main__':
    main()
