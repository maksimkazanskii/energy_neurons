#!/usr/bin/env python3
"""Full native-512 CIFAR-100 experiments, without transfer.

Companion to the calibrated run_embeddings.py and unchanged memory_engine.py.
Reuses the frozen protocol, caches, tuning and reference results.
"""
import argparse
import copy
import csv
import itertools
import json
import math
import shutil
from pathlib import Path

import run_embeddings as core

N0, B0 = 5000, 262144
LOCAL = ['local_rbf','local_hopfield','energy','energy_m','energy_n','energy_mn','energy_mn_nohebb']
STEPS = [m for m in LOCAL if m != 'local_rbf']
NS = [1000,2000,5000,10000]
BS = [65536,131072,262144,524288]
US = [1,4,16,64]
TS = [1,4,8,16,32]

def plan():
    yield ('reference', 'reference', N0, B0, {}, core.MODELS)
    for n in NS: yield (f'capacity_{n}','capacity',n,B0,{},core.MODELS)
    for b in BS: yield (f'budget_{b}','budget',N0,b,{},core.MODELS)
    for u in US: yield (f'units_{u}','units',N0,B0,{'units':u},LOCAL)
    for t in TS: yield (f'steps_{t}','steps',N0,B0,{'steps':t},STEPS)

def configurations(section):
    return [v for v in plan() if section=='all' or v[1]==section or
            (section=='mechanism' and v[1] in ('units','steps'))]

def variant(a,n,b):
    v=copy.copy(a)
    v.memories=n; v.budget=b; v.cache_hashes={}
    return v

def expected_spec(a,model,hp,seed,cache_sha):
    return dict(experiment=core.experiment_spec(a),model=model,params=hp,
                seed=seed,split='test',checkpoints=core.checkpoints(a.memories),
                cache_sha=cache_sha)

def valid(f,spec):
    try:
        if json.loads(f.with_suffix('.json').read_text())!=spec: return False
        with f.open() as h: rows=list(csv.DictReader(h))
        cs=spec['checkpoints']; b=spec['experiment']['budget']
        return (len(rows)==len(cs)*len(core.PAIRS) and
                {(int(v['seen']),float(v['noise']),float(v['mask'])) for v in rows}
                ==set(itertools.product(cs,core.NOISE,core.MASK)) and
                all(v['model']==spec['model'] and int(v['seed'])==spec['seed'] and
                    0<=float(v['retrieval'])<=1 and 0<=int(v['bytes'])<=b and
                    0<=float(v['forgetting'])<=1 and int(v['queries'])>0 and
                    all(math.isfinite(float(v[k])) and float(v[k])>=0
                        for k in ('mse','forgetting','update_seconds','query_seconds'))
                    for v in rows))
    except (OSError,ValueError,KeyError): return False

def selection(a,freeze=False):
    selected=json.loads((a.root/'tuning'/'selected.json').read_text())
    if selected['spec']!=core.experiment_spec(a):
        raise ValueError('Selection does not match the existing runner/engine or reference options')
    if set(selected['params'])!=set(core.MODELS)-{'identity'}:
        raise ValueError('Complete tuning of all 13 tunable models first')
    # Verify that each selected grid point has completed all three development seeds.
    dh={str(s):core.sha(core.cache_path(a,s,'dev')) for s in core.SEEDS}
    if selected.get('development_cache_sha')!=dh:
        raise ValueError('Development cache changed after tuning')
    for model,hp in selected['params'].items():
        if hp not in core.grid(model):
            raise ValueError(f'Selected parameters outside original grid: {model}')
        folder=a.root/'tuning'/model/core.digest(hp)
        for seed in core.SEEDS:
            f=folder/f'{model}_{seed}.csv'
            spec=dict(experiment=selected['spec'],model=model,params=hp,seed=seed,
                      split='dev',checkpoints=[N0],cache_sha=dh[str(seed)])
            if not valid(f,spec): raise ValueError(f'Invalid selected development run: {f}')
    manifest=a.root/'selection.json'
    if manifest.exists():
        if json.loads(manifest.read_text())!=selected:
            raise ValueError('Frozen final selection differs from current tuning selection')
    elif freeze: core.write_json(manifest,selected)
    return selected

def get_cache(a,seed):
    """Reuse the original runner's cache format; derive nested smaller prefixes."""
    import torch
    path=core.cache_path(a,seed,'test')
    if path.exists(): return core.load_cache(a,seed,'test')
    if a.memories<N0:
        parent=variant(a,N0,B0)
        base=core.prepare(parent,seed,'test')
        ids=core.stream_ids(a,seed,'test')
        cs=core.checkpoints(a.memories)
        union=torch.unique(torch.cat([core.query_indices(i,a.eval_limit,seed) for i in cs]))
        pos=torch.searchsorted(base['union'],union)
        if not torch.equal(ids,base['ids'][:a.memories]) or not torch.equal(base['union'][pos],union):
            raise ValueError('Nested stream/query prefix mismatch')
        obj=dict(base)
        obj.update(ids=ids,union=union,checkpoints=cs,
                   clean=base['clean'][:a.memories].clone(),
                   queries=base['queries'][:,pos].clone(),
                   encode_seconds=0.0,derived_from=str(core.cache_path(parent,seed,'test')))
        core.atomic_torch_save(obj,path)
        print(f'Derived N={a.memories} seed={seed} from existing N=5000 cache',flush=True)
        return core.load_cache(a,seed,'test')
    return core.prepare(a,seed,'test')

def effective(hp,override):
    proposed=hp|override
    # Match the original reference metadata exactly when a sweep has no effect.
    return hp if (core.BASE|proposed)==(core.BASE|hp) else proposed

def canonical(name,n,b,hp,base_hp):
    if (n,b)==(N0,B0) and hp==base_hp: return 'reference'
    return name

def run(a):
    selected=selection(a,freeze=True)
    jobs=configurations(a.section)
    total=sum(len(v[5])*len(core.FINAL_SEEDS) for v in jobs)
    done=0
    # Process one feature-cache size and seed at a time; don't keep all seeds in RAM.
    for n in dict.fromkeys(v[2] for v in jobs):
        for seed in core.FINAL_SEEDS:
            data=get_cache(variant(a,n,B0),seed)
            cache_sha=core.sha(core.cache_path(variant(a,n,B0),seed,'test'))
            for name,_,size,b,override,models in jobs:
                if size!=n: continue
                v=variant(a,n,b); v.cache_hashes[('test',seed)]=cache_sha
                for m in models:
                    base_hp=selected['params'].get(m,{})
                    hp=effective(base_hp,override)
                    home=canonical(name,n,b,hp,base_hp)
                    folder=a.root/home
                    f=folder/f'{m}_{seed}.csv'; spec=expected_spec(v,m,hp,seed,cache_sha)
                    done+=1
                    if valid(f,spec):
                        print(f'[{done}/{total}] REUSE {home}: {m} {seed}',flush=True)
                    else:
                        print(f'[{done}/{total}] RUN {home}: {m} {seed}',flush=True)
                        core.execute(v,m,hp,seed,'test',data,folder,core.checkpoints(n))
                        if not valid(f,spec): raise ValueError(f'Invalid run after execution: {f}')
                    if name!=home:
                        dst=a.root/name/f.name
                        if not valid(dst,spec):
                            dst.parent.mkdir(parents=True,exist_ok=True)
                            for source,target in [(f,dst),(f.with_suffix('.json'),dst.with_suffix('.json'))]:
                                tmp=target.with_suffix(target.suffix+'.tmp')
                                shutil.copy2(source,tmp); tmp.replace(target)
            del data
    print(f'Finished {done} logical runs (including reused reference configurations)',flush=True)

def summarize(a):
    import pandas as pd
    selected=selection(a)
    if not (a.root/'selection.json').exists(): raise ValueError('Run final evaluation first')
    rows=[]; cache_hashes={}
    # Strictly require every original D4 sweep/model/seed, with valid provenance.
    for name,kind,n,b,over,models in plan():
        v=variant(a,n,b)
        for seed in core.FINAL_SEEDS:
            key=(n,seed)
            if key not in cache_hashes: cache_hashes[key]=core.sha(core.cache_path(v,seed,'test'))
            for model in models:
                hp=effective(selected['params'].get(model,{}),over)
                f=a.root/name/f'{model}_{seed}.csv'
                spec=expected_spec(v,model,hp,seed,cache_hashes[key])
                if not valid(f,spec): raise ValueError(f'Missing/invalid sweep result: {f}; rerun the corresponding section')
                d=pd.read_csv(f); d=d[d.seen==n]
                rows.append(dict(dataset='CIFAR-100-Emb',experiment=name,kind=kind,n=n,
                    budget_kib=b/1024,units=(core.BASE|hp)['units'],
                    steps=(core.BASE|hp)['steps'],model=model,seed=seed,
                    retrieval=100*d.retrieval.mean(),forgetting=100*d.forgetting.mean(),
                    mse=d.mse.mean(),storage_kib=d.bytes.max()/1024,
                    update_ms=1000*d.update_seconds.max()/n,
                    evaluation_ms=1000*d.query_seconds.sum()/d.queries.sum(),
                    source=str(f)))
    data=pd.DataFrame(rows)
    out=a.root/'report'; out.mkdir(parents=True,exist_ok=True)
    data.to_csv(out/'all_sweeps_per_seed.csv',index=False)
    metrics=['retrieval','forgetting','mse','storage_kib','update_ms','evaluation_ms']
    summary=data.groupby(['experiment','model','n','budget_kib','units','steps'])[metrics].agg(['mean','std','count'])
    summary.to_csv(out/'all_sweeps_summary.csv')
    # Separate outputs compatible with the original D4 statistics schemas.
    cap=data[data.kind.isin(['reference','capacity','budget'])]
    cap.to_csv(out/'capacity_per_seed.csv',index=False)
    cap.groupby(['dataset','experiment','n','budget_kib','model'])[metrics].agg(['mean','std','count']).to_csv(out/'capacity_summary.csv')
    mech=data[data.kind.isin(['units','steps'])].copy()
    mech['x']=[r.units if r.kind=='units' else r.steps for r in mech.itertuples()]
    mech.to_csv(out/'mechanism_per_seed.csv',index=False)
    mech.groupby(['dataset','experiment','x','model'])[metrics].agg(['mean','std','count']).to_csv(out/'mechanism_summary.csv')
    core.report(a)
    plots(a,data,out)
    print(f'Validated {len(data)} logical runs; reports saved in {out}',flush=True)

def plots(a,data,out):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    style={
        'identity':('black',':','o'),'knn':('#08306b','-','o'),
        'rbf':('#2171b5','--','o'),'local_rbf':('#2171b5','-','o'),
        'hopfield_iter':('#6baed6','-','o'),'local_hopfield':('#6baed6','--','v'),
        'fkm':('#2171b5','-.','P'),'ae':('#6a51a3','--','o'),
        'ae_replay':('#6a51a3','-','o'),'energy':('#e6550d',':','o'),
        'energy_m':('#e6550d','--','s'),'energy_n':('#e6550d','-.','^'),
        'energy_mn':('#e6550d','-','o'),'energy_mn_nohebb':('#e6550d',(0,(10,4)),'D')}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,
                         'legend.fontsize':9,'xtick.labelsize':10,'ytick.labelsize':10,
                         'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
                         'grid.alpha':.18,'grid.linewidth':.7})
    capacity_models=[m for m in core.MODELS if not m.startswith('energy') or m in ('energy_mn','energy_mn_nohebb')]
    def draw(ax,kind,x,metric,models,xs,title,xlabel,letter):
        subset=data[data.kind==kind]
        for m in models:
            g=subset[subset.model==m].groupby(x)[metric].agg(['mean','std']).reindex(xs)
            if g['mean'].isna().any(): raise ValueError(f'Incomplete curve {kind}/{m}')
            c,ls,marker=style[m]; y=g['mean'].to_numpy(); sd=g['std'].to_numpy()
            low=np.maximum(0,y-sd); high=y+sd
            if metric in ('retrieval','forgetting'): high=np.minimum(100,high)
            ax.fill_between(xs,low,high,color=c,alpha=.15,linewidth=0,zorder=2)
            ax.plot(xs,y,color=c,linestyle=ls,marker=marker,ms=4 if m=='energy_mn_nohebb' else 3,
                    markerfacecolor='none' if m=='energy_mn_nohebb' else c,
                    alpha=1 if m=='identity' else .7,lw=1.8 if m=='identity' or m.startswith('energy') else 1.2,
                    zorder=10 if m=='identity' else 3,label=core.LABELS[m])
        ax.set_xscale('log',base=10 if kind=='capacity' else 2)
        ax.set_xticks(xs,[f'{int(s/1000)}k' for s in xs] if kind=='capacity' else [f'{s:g}' for s in xs])
        ax.minorticks_off(); ax.grid(True); ax.set_axisbelow(True)
        ax.set_xlabel(xlabel); ax.set_ylabel({'retrieval':'Retrieval accuracy (%)','forgetting':'Forgetting (%)','evaluation_ms':'Evaluation time (ms/query)'}[metric])
        ax.set_ylim(bottom=0,top=100 if metric in ('retrieval','forgetting') else None)
        ax.set_title(f'({letter})',loc='left',fontweight='bold',fontsize=13,pad=8)
        ax.set_title(title,loc='center',fontsize=12,fontweight='semibold',pad=8)
    def finish(fig,axes,models,name):
        items={}
        for ax in axes:
            h,l=ax.get_legend_handles_labels(); items.update(zip(l,h))
        labels=[core.LABELS[m] for m in models if core.LABELS[m] in items]
        fig.legend([items[l] for l in labels],labels,ncol=6,loc='lower center',frameon=False)
        fig.tight_layout(rect=(0,.13,1,1))
        for ext in ('pdf','png'): fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4.2))
    draw(axes[0],'capacity','n','retrieval',capacity_models,NS,'Memory capacity','Number of acquired observations ($N$)','a')
    draw(axes[1],'budget','budget_kib','retrieval',capacity_models,[b/1024 for b in BS],'Storage budget','Storage budget (KiB)','b')
    draw(axes[2],'capacity','n','forgetting',capacity_models,NS,'Forgetting','Number of acquired observations ($N$)','c')
    finish(fig,axes,capacity_models,'capacity_embeddings')
    fig,axes=plt.subplots(1,3,figsize=(15,4.2))
    draw(axes[0],'units','units','retrieval',LOCAL,US,'Memory units','Number of local memory units ($M$)','a')
    draw(axes[1],'steps','steps','retrieval',STEPS,TS,'Relaxation depth','Relaxation steps ($T$)','b')
    draw(axes[2],'steps','steps','evaluation_ms',STEPS,TS,'Evaluation time','Relaxation steps ($T$)','c')
    finish(fig,axes,LOCAL,'mechanism_embeddings')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['run','report','plan'])
    p.add_argument('--section',choices=['all','reference','capacity','budget','mechanism','units','steps'],default='all')
    p.add_argument('--root',type=Path,default=core.DEFAULT_ROOT)
    p.add_argument('--data',default='data/cifar100')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--image-size',type=int,default=128)
    p.add_argument('--eval-limit',type=int,default=500)
    p.add_argument('--eval-batch',type=int,default=16)
    p.add_argument('--extract-batch',type=int,default=64)
    p.add_argument('--finalists',type=int,default=3)
    a=p.parse_args()
    a.dim=512; a.memories=N0; a.budget=B0; a.synthetic=False; a.models=core.MODELS; a.cache_hashes={}
    if a.mode=='plan':
        total=0
        for name,kind,n,b,override,models in configurations(a.section):
            nr=len(models)*len(core.FINAL_SEEDS); total+=nr
            print(f'{name:16s} N={n:5d} B={b//1024:3d} KiB override={str(override):16s} models={len(models):2d} runs={nr}')
        print(f'Total logical runs: {total} (reference duplicates are reused)')
        return
    if 'embeddings_calibrated' not in a.root.name or 'synthetic' in a.root.name:
        p.error('Use the native-512 real experiment root')
    if min(a.threads,a.eval_limit,a.eval_batch,a.extract_batch)<=0: p.error('Invalid options')
    import torch
    torch.set_num_threads(a.threads); torch.manual_seed(42)
    core.load_protocol(a)
    if a.mode=='run': run(a)
    else: summarize(a)
if __name__=='__main__': main()
