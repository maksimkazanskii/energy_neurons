#!/usr/bin/env bash
set -euo pipefail
cd "${1:-.}"
python - <<'PY'
from pathlib import Path
import csv,math,statistics as st,sys
R=Path('results/article/d4_full')
E=Path('results/article/cifar100_embeddings_gallery_free_raw_two_params')
O=E/'tables'
groups={'omniglot':'Omniglot','embeddings':'CIFAR-100 embeddings'}
models=dict(identity='Identity',mean='Running Mean',knn='kNN',rbf='RBF',local_rbf='Local RBF',hopfield_iter='Hopfield',local_hopfield='Local Hopfield',fkm='FKM',ae='AE',ae_replay='AE-Replay',energy='EN',energy_m='EN-M',energy_n='EN-N',energy_mn='EN-MN',energy_mn_nohebb='EN-MN-NoHebb')
grids={
    'omniglot': {(x,y) for x in (0,.5,1,1.5,2,3) for y in (0,.5,.75,.9,.95)},
    'embeddings': {(x,y) for x in (0,.02,.025,.03,.04,.05) for y in (0,.001,.0025,.005,.0075)}
}
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def source(g,m):
    return R/'omniglot' if g=='omniglot' else E
cols=['Success','Success_SD','MSE','MSE_SD','F','F_SD']
def verify(v):
    if not all(math.isfinite(x) and x>=0 for x in v) or v[0]>100 or v[4]>100:
        raise ValueError('invalid metric')
def collect(g,m):
    root=source(g,m)/'reference'
    scores=[]
    for seed in range(5):
        p=root/f'{m}_{seed}.csv'
        data=[r for r in rows(p) if int(r['seen'])==5000]
        if len(data)!=30 or {(float(r['noise']),float(r['mask'])) for r in data}!=grids[g]:
            raise ValueError(f'Incomplete or duplicate conditions in {p}')
        values=[]
        for r in data:
            if r['model']!=m or int(r['seed'])!=seed or not 0<=int(r['bytes'])<=262144:
                raise ValueError(f'Wrong run or budget in {p}')
            a,b,c=float(r['retrieval'])*100,float(r['mse']),float(r['forgetting'])*100
            verify([a,0,b,0,c,0])
            values.append((a,b,c))
        scores.append([st.mean(x) for x in zip(*values)])
    return [v for x in zip(*scores) for v in (st.mean(x),st.stdev(x))],str(root)
result={}
records=[]
errors=[]
for g in groups:
    for m in models:
        if g=='omniglot' and m=='mean':
            continue
        try:
            v,path=collect(g,m)
            verify(v)
            result[g,m]=v
            records.append([groups[g],m,5,*v,path])
        except (OSError,ValueError,KeyError) as e:
            errors.append(f'{g} {m}: {e}')
if errors:
    sys.exit('\n'.join(errors)+'\nNo new table written. Resolve missing or invalid rows first.')
lines=[r'\begin{table}[h]',r'\centering',r'\scriptsize',r'\setlength{\tabcolsep}{2.5pt}',r'\renewcommand{\arraystretch}{1.15}',r'\begin{tabular}{lcccccc}',r'\toprule',
' & '+' & '.join(r'\multicolumn{3}{c}{'+n+'}' for n in groups.values())+r' \\',
r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
'Model & '+' & '.join([r'Acc. $\uparrow$ & MSE $\downarrow$ & F. $\downarrow$', r'Rec. $\uparrow$ & MSE $\downarrow$ & F. $\downarrow$'])+r' \\',r'\midrule']
for m,label in models.items():
    if m=='energy': lines.append(r'\midrule')
    cells=[label]
    for g in groups:
        if (g,m) not in result:
            cells.extend(['--']*3)
            continue
        v=result[g,m]
        for j in (0,2,4):
            rank=None
            if j != 4:
                # Treat numerically equivalent embedding variants as tied.
                def rank_value(k):
                    if g=='embeddings':
                        k={'energy_m':'energy','energy_mn':'energy_n'}.get(k,k)
                    return result[g,k][j]
                rank=sorted({rank_value(k) for k in models if (g,k) in result},reverse=j==0).index(rank_value(m))
            d=3
            s=rf'{v[j]:.{d}f}\pm{v[j+1]:.{d}f}'
            if rank is not None and rank<2: s=[r'\mathbf{',r'\underline{'][rank]+s+'}'
            cells.append('$'+s+'$')
    lines.append(' & '.join(cells)+r' \\')
lines += [r'\bottomrule',r'\end{tabular}',
r'\caption{Associative memory after $N=5000$ observations under a $256$~KiB storage budget. We average over 30 corruption conditions per seed and report the mean $\pm$ standard deviation across five seeds. Acc. denotes Omniglot instance retrieval accuracy, Rec. denotes CIFAR-100 gallery-free recovery, and F. denotes forgetting (all in percent). MSE is the mean squared reconstruction error per coordinate. Both datasets use independently selected hyperparameters. Running Mean was evaluated only on CIFAR-100. Bold and underlined values indicate the best and second-best retrieval, recovery, and MSE means before rounding, treating equivalent embedding variants as tied. Forgetting is not ranked because low forgetting need not imply successful memory acquisition.}',
r'\label{tab:reference_memory}',r'\end{table}']
O.mkdir(parents=True,exist_ok=True)
with (O/'table_reference.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['Group','Model','Seeds',*cols,'Source'])
    w.writerows(records)
tex='\n'.join(lines)+'\n'
(O/'table_reference.tex').write_text(tex)
print(tex)
print(f'Saved {len(records)} model-dataset summaries to {O}')
PY
