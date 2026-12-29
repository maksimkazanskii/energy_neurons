"""Generate three standalone Figure 3 panels from existing results."""
import argparse
from pathlib import Path
import itertools
import plot_reference_memory_embeddings as ref
import plot_mechanism_memory_embeddings as mech
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def timing_data(root):
    rows = []
    for t, model, seed in itertools.product(mech.STEPS, mech.panel_models('Omniglot', 'steps'), range(5)):
        path = root / f'steps_{t}' / f'{model}_{seed}.csv'
        d = pd.read_csv(path)
        d = d[d.seen == 5000]
        if len(d) != 30 or set(zip(d.noise, d['mask'])) != mech.PAIRS or not d.model.eq(model).all() or not d.seed.eq(seed).all():
            raise ValueError(f'{path}: invalid checkpoint')
        cols = ['retrieval','forgetting','mse','bytes','update_seconds','query_seconds','queries']
        if (not np.isfinite(d[cols].to_numpy(dtype=float)).all() or (d[cols] < 0).any().any() or (d[['retrieval','forgetting']] > 1).any().any() or d.bytes.nunique() != 1 or d.bytes.max() > 262144 or d.update_seconds.nunique() != 1 or (d.queries <= 0).any()):
            raise ValueError(f'{path}: invalid metrics, storage or timing')
        rows.append(dict(dataset='Omniglot', experiment=f'steps_{t}', x=t, model=model, seed=seed, evaluation_ms=1000*d.query_seconds.sum()/d.queries.sum()))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--omniglot', type=Path, default=Path('results/article/d4_full/omniglot'))
    p.add_argument('--cifar-embeddings', type=Path, default=Path('results/article/cifar100_embeddings_gallery_free_raw_two_params'))
    p.add_argument('--out', type=Path, default=Path('results/article/cifar100_embeddings_gallery_free_raw_two_params/figures'))
    p.add_argument('--selected', action='store_true', help='Omit EN, EN-M and EN-N from noise panels, matching reference script')
    a = p.parse_args()
    raw = ref.load(a.omniglot, range(5))
    emb = ref.load(a.cifar_embeddings, range(5), True)
    timing = timing_data(a.omniglot)
    if a.selected:
        ref.PLOT_EXCLUDE.update(['energy','energy_m','energy_n'])
    a.out.mkdir(parents=True, exist_ok=True)
    # Same colors and line styles across all panels.
    for m in mech.STYLE:
        if m in ref.STYLE:
            mech.STYLE[m] = (*ref.STYLE[m], ref.MARKERS.get(m,'o'))
    for letter, data, embedding in [('a',raw,False),('b',emb,True)]:
        fig, ax = plt.subplots(figsize=(5.4,4.6))
        ref.draw(ax,data,'noise','',letter,embedding=embedding)
        ax.set_title('CIFAR-100 embeddings' if embedding else 'Omniglot',loc='center')
        if embedding:
            ax.set_ylabel('Gallery-free recovery (%)')
            ax.tick_params(axis='x',labelrotation=35)
        ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.27),fontsize=8,handlelength=2.8,columnspacing=.8)
        fig.subplots_adjust(left=.16,right=.97,top=.90,bottom=.39)
        ref.save(fig,a.out/f'figure3_{letter}')
    fig,ax=plt.subplots(figsize=(5.4,4.6))
    mech.panel(ax,timing,'Omniglot','steps','evaluation_ms','c')
    ax.set_title('Omniglot',loc='center')
    mech.legend(fig,mech.panel_models('Omniglot','steps'))
    fig.subplots_adjust(left=.16,right=.97,top=.90,bottom=.39)
    mech.save(fig,a.out,'figure3_c')
    print(f'Saved Figure 3 panels (PDF and PNG) to {a.out}')

if __name__ == '__main__':
    main()
