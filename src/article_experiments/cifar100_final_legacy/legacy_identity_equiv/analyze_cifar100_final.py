import argparse
from pathlib import Path
import pandas as pd
from plan import plan
from run_cifar100_final import complete
p=argparse.ArgumentParser();p.add_argument('--data',default='results/article/cifar100');p.add_argument('--seeds',nargs='+',type=int,default=list(range(5)));p.add_argument('--strict',action='store_true');a=p.parse_args();root=Path(a.data);out=root/'paper_analysis';out.mkdir(parents=True,exist_ok=True)
rows=[];missing=[]
for name,n,b,u,s,models in plan():
 for model in models:
  for seed in a.seeds:
   f=root/name/f'{model}_{seed}.csv'
   if not complete(f,n,model,seed):missing.append(dict(experiment=name,model=model,seed=seed));continue
   d=pd.read_csv(f);d['experiment']=name;d['budget']=b;d['units']=u;d['steps']=s;d['target_n']=n;rows.append(d)
pd.DataFrame(missing,columns=['experiment','model','seed']).to_csv(out/'missing.csv',index=False)
print('Completed:',len(rows),'Missing:',len(missing))
if not rows:raise SystemExit('No complete runs')
d=pd.concat(rows,ignore_index=True);d.to_csv(out/'all_checkpoints.csv',index=False);d=d[d.seen==d.target_n];keys=['experiment','model','seed'];metrics=['retrieval','mse','forgetting'];g=d.groupby(keys);v=g[metrics].mean();v['bytes']=g.bytes.max();v['update_seconds']=g.update_seconds.max();v['query_ms']=g.query_seconds.sum()/g.queries.sum()*1000
for name,subset in [('clean',d[(d.noise==0)&(d['mask']==0)]),('mask75',d[(d.noise==0)&(d['mask']==.75)]),('noise1',d[(d.noise==1)&(d['mask']==0)])]:
 for m in ['retrieval','mse']:v[name+'_'+m]=subset.groupby(keys)[m].mean()
v.to_csv(out/'per_seed.csv');summary=v.groupby(level=[0,1]).agg(['mean','std','count']);summary.to_csv(out/'summary.csv');print(summary.loc[:,[(m,'mean') for m in v.columns]+[('retrieval','count')]].round(4).to_string());d.groupby(['experiment','model','noise','mask'])[metrics].agg(['mean','std','count']).to_csv(out/'corruption.csv')
w=v.reset_index().pivot(index=['experiment','seed'],columns='model',values=metrics);pairs=[]
for model in sorted(d.model.unique()):
 if model=='energy_mn' or ('retrieval','energy_mn') not in w:continue
 delta=pd.DataFrame({m:w[m]['energy_mn']-w[m][model] for m in metrics}).dropna().reset_index();delta['baseline']=model;pairs.append(delta)
if pairs:
 z=pd.concat(pairs);z.to_csv(out/'paired_differences.csv',index=False);z.groupby(['experiment','baseline'])[metrics].agg(['mean','std','count']).to_csv(out/'paired_summary.csv')
if a.strict and missing:raise SystemExit('Incomplete suite; see missing.csv')
