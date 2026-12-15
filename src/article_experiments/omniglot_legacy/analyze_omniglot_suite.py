import argparse
from pathlib import Path
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--data',default='results/omniglot/suite');a=p.parse_args();root=Path(a.data)
rows=[]
for f in sorted(root.glob('*/*_*.csv')):
 d=pd.read_csv(f); n= int(f.parent.name.split('_')[-1]) if f.parent.name.startswith('capacity_') else 1000
 d=d[d.seen==n].copy()
 if len(d)!=30 or len(d[['noise','mask']].drop_duplicates())!=30: print('Incomplete:',f);continue
 d['experiment']=f.parent.name;rows.append(d)
if not rows: raise SystemExit('No completed runs')
d=pd.concat(rows,ignore_index=True)
metrics=['retrieval','mse','forgetting']
keys=['experiment','model','seed']
s=d.groupby(keys)[metrics].mean();s['bytes']=d.groupby(keys).bytes.max()
for name,subset in [('clean',d[(d.noise==0)&(d['mask']==0)]),('mask75',d[(d.noise==0)&(d['mask']==.75)]),('noise1',d[(d.noise==1)&(d['mask']==0)])]:
 for m in ['retrieval','mse']: s[name+'_'+m]=subset.groupby(keys)[m].mean()
summary=s.groupby(level=[0,1]).agg(['mean','std','count']);summary.to_csv(root/'summary.csv');s.to_csv(root/'per_seed.csv')
print(summary.loc[:,[(m,'mean') for m in s.columns]+[('retrieval','count')]].round(4).to_string())
w=s.reset_index().pivot(index=['experiment','seed'],columns='model',values=metrics)
if ('retrieval','energy_mn_nohebb') in w and ('retrieval','energy_mn') in w:
 delta=pd.DataFrame({m:w[m]['energy_mn']-w[m]['energy_mn_nohebb'] for m in metrics}).dropna();delta.to_csv(root/'hebbian_paired.csv');print('\nHebbian minus no Hebbian (paired):\n',delta.groupby(level=0).agg(['mean','std','count']).round(4))
