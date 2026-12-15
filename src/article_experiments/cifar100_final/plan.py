# Single source of truth for launcher and analyzer.
REF=['identity','rbf','local_rbf','knn','hopfield_iter','ae','ae_replay','energy','energy_m','energy_n','energy_mn','energy_mn_nohebb']
COMP=['rbf','local_rbf','knn','hopfield_iter','ae_replay','energy_mn']
def plan():
 yield 'reference',1000,262144,16,8,REF
 for b in (65536,131072,262144,524288): yield f'budget_{b}',1000,b,16,8,COMP
 for n in (1000,2000,5000,10000): yield f'capacity_{n}',n,262144,16,8,COMP+['identity']
NOISE=[0,.5,1,1.5,2,3]; MASK=[0,.5,.75,.9,.95]
def checkpoints(n): return [c for c in (100,250,500,750,1000,2000,5000,10000) if c<=n]
