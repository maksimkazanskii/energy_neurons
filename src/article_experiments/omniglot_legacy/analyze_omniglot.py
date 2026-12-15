import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(description='Analyze Omniglot associative memory CSV results')
p.add_argument('--data', required=True, type=Path)
p.add_argument('--out', type=Path)
a=p.parse_args(); out=a.out or a.data/'analysis'; out.mkdir(parents=True,exist_ok=True)
cols=['model','seed','seen','noise','mask','retrieval','mse','forgetting','bytes','update_seconds','query_seconds','queries']
frames=[]
for f in sorted(a.data.glob('*.csv')):
    d=pd.read_csv(f)
    if set(cols)<=set(d): frames.append(d[cols])
if not frames: raise SystemExit('No benchmark CSV files found')
d=pd.concat(frames,ignore_index=True)
keys=['model','seed','seen','noise','mask']
if d.duplicated(keys).any(): raise SystemExit('Duplicate experimental rows; check input files')
metrics=['retrieval','mse','forgetting']
last=d.seen.max(); f=d[d.seen==last].copy()
# Compare only common seed/condition combinations across models.
models=sorted(f.model.unique()); common=f.groupby(['seed','noise','mask']).model.nunique(); common=common[common==len(models)].reset_index()[['seed','noise','mask']]
f=f.merge(common,on=['seed','noise','mask'])
if f.empty: raise SystemExit('No shared final conditions across models')
print(f'Final checkpoint: {last}; models: {len(models)}; shared seed/condition combinations: {len(common)}')
if set(d.model)!=set(models): print('WARNING: some models have not reached final checkpoint:',set(d.model)-set(models))
seed=f.groupby(['model','seed'])[metrics].mean()
summary=seed.groupby('model').agg(['mean','std','count']); summary.columns=['_'.join(c) for c in summary.columns]
cost=f.groupby(['model','seed']).agg(bytes=('bytes','max'),update_seconds=('update_seconds','max'),query_seconds=('query_seconds','mean')).groupby('model').mean()
summary=summary.join(cost).sort_values('mse_mean'); summary.to_csv(out/'summary.csv'); print('\nFINAL (equal weight per corruption condition; SD across seeds)\n',summary.round(5).to_string())
condition=f.groupby(['model','noise','mask'])[metrics].agg(['mean','std','count']); condition.to_csv(out/'by_corruption.csv')
for metric in metrics:
    print('\n',metric.upper(),'BY CORRUPTION\n',f.pivot_table(index=['noise','mask'],columns='model',values=metric).round(4).to_string())
    fig,ax=plt.subplots(figsize=(10,5))
    # use only shared seed/corruption combinations at each checkpoint
    counts=d.groupby(['seen','seed','noise','mask']).model.nunique(); valid=counts[counts==len(models)].reset_index()[['seen','seed','noise','mask']]
    curve=d[d.model.isin(models)].merge(valid,on=['seen','seed','noise','mask']).groupby(['model','seen','seed'])[metric].mean().groupby(['model','seen']).agg(['mean','std']).reset_index()
    curve.to_csv(out/f'{metric}_curve.csv',index=False)
    for m,g in curve.groupby('model'):
        ax.plot(g.seen,g['mean'],marker='o',label=m)
    ax.set(xlabel='Memories seen',ylabel=metric,title=f'{metric} across shared corruption conditions'); ax.legend(ncol=2,fontsize=8); fig.tight_layout(); fig.savefig(out/f'{metric}_curve.png',dpi=160); plt.close(fig)
    for m,g in f.groupby('model'):
        t=g.pivot_table(index='noise',columns='mask',values=metric)
        fig,ax=plt.subplots(figsize=(7,5)); im=ax.imshow(t.values,aspect='auto',vmin=0,vmax=1 if metric!='mse' else max(f.mse.max(),1e-9)); fig.colorbar(im,ax=ax,label=metric)
        ax.set(xticks=range(len(t.columns)),xticklabels=t.columns,yticks=range(len(t.index)),yticklabels=t.index,xlabel='Mask fraction',ylabel='Gaussian noise',title=f'{m}: {metric} at {last} memories')
        for i in range(len(t.index)):
            for j in range(len(t.columns)): ax.text(j,i,f'{t.iloc[i,j]:.3f}',ha='center',va='center',fontsize=8,color='white' if im.norm(t.iloc[i,j])<.5 else 'black')
        fig.tight_layout(); fig.savefig(out/f'{m}_{metric}_heatmap.png',dpi=150); plt.close(fig)
# Paired condition/seed differences: positive means Energy is better.
rows=[]
if 'energy' in models:
    e=f[f.model=='energy']
    for m in ['identity','local_rbf','rbf','knn','hopfield','fixed','allocation','one_step','ae','ae_replay']:
        b=f[f.model==m]; z=e.merge(b,on=['seed','noise','mask','seen'],suffixes=('_energy','_baseline'))
        for _,r in z.iterrows():
            rows.append(dict(baseline=m,seed=r.seed,noise=r.noise,mask=r['mask'],retrieval_gain_pp=100*(r.retrieval_energy-r.retrieval_baseline),mse_reduction=r.mse_baseline-r.mse_energy,mse_reduction_pct=100*(r.mse_baseline-r.mse_energy)/r.mse_baseline if r.mse_baseline>0 else np.nan,forgetting_reduction=r.forgetting_baseline-r.forgetting_energy))
    if rows:
        z=pd.DataFrame(rows); z.to_csv(out/'energy_paired.csv',index=False); print('\nENERGY VS BASELINES (positive favors Energy)\n',z.groupby('baseline')[['retrieval_gain_pp','mse_reduction','forgetting_reduction']].mean().round(5).to_string())
        if 'identity' in models:
            print('\nENERGY VS IDENTITY BY CONDITION\n',z[z.baseline=='identity'].groupby(['noise','mask'])[['retrieval_gain_pp','mse_reduction']].mean().round(5).to_string())
print('\nSingle seed means descriptive results only; SD is across seeds, not corruption conditions. Gallery retrieval is not independent evidence of memory retention; inspect identity and MSE.'); print('Saved:',out)
