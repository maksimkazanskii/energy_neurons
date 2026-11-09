"""25 scalar-neuron Hebbian landscape experiments: target capacity N x input groups G.
Run: python experiment_25.py --out results/experiment_25
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

VALUES = (2, 4, 8, 16, 32)

def simulate(n, g, seed, steps_per_group=150, resolution=1801):
    rng = np.random.default_rng(seed)
    grid = np.linspace(-2.5, 2.5, resolution)
    # N sets the landscape's spatial resolution (basis width and count).
    centers = np.linspace(-2.2, 2.2, max(33, 8*n+1))
    sigma = 0.35 * (4.4 / max(n-1, 1))
    sigma = min(sigma, 0.42)
    phi_grid = np.exp(-0.5*((grid[:,None]-centers[None,:])/sigma)**2)
    w = np.zeros(len(centers))
    kappa, eta, decay = 0.08, 0.025, 0.006
    groups = np.linspace(-2, 2, g)
    milestones = [0, 1, 2, 3, 4]
    total = steps_per_group*g
    checkpoints = sorted(set(int(total * q/4) for q in milestones))
    snapshots = {0: w.copy()}
    for t in range(1, total+1):
        u = rng.choice(groups) + rng.normal(0, min(0.04, sigma*0.15))
        a = np.exp(-0.5*((u-centers)/sigma)**2)
        # Clamped post activity equals input activity; Hebbian-like local coactivity.
        w = (1-decay)*w + eta*a*a
        if t in checkpoints: snapshots[t] = w.copy()
    energies = []
    for t in checkpoints:
        e = 0.5*kappa*grid**2 - phi_grid @ snapshots[t]
        energies.append(e)
    # Count local minima using geometric extrema; exclude tiny numerical ripples.
    final = energies[-1]
    idx, _ = find_peaks(-final, prominence=0.015, distance=max(1, int(0.045/(grid[1]-grid[0]))))
    return grid, energies, grid[idx], groups, checkpoints, sigma

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='results/experiment_25')
    p.add_argument('--steps-per-group', type=int, default=150)
    p.add_argument('--seed', type=int, default=7)
    args = p.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(5, 5, figsize=(20, 15), sharex=True)
    counts = np.zeros((5,5), dtype=int)
    lines = []
    for i,n in enumerate(VALUES):
        for j,g in enumerate(VALUES):
            grid, energies, minima, groups, times, sigma = simulate(n,g,args.seed+100*i+j,args.steps_per_group)
            counts[i,j] = len(minima)
            ax = axes[i,j]
            # Shift each curve by its own minimum to reveal well geometry.
            for k,(t,e) in enumerate(zip(times,energies)):
                ax.plot(grid, e-e.min(), lw=1.1, alpha=0.9, label=f'{t}' if (i==0 and j==0) else None)
            for u in groups:
                ax.axvline(u, ls=':', lw=.35, color='gray', alpha=.35)
            ax.set_title(f'N={n}, G={g}  |  minima={len(minima)}', fontsize=10)
            ax.tick_params(labelsize=8)
            lines.append(f'{n},{g},{len(minima)},{sigma:.6f},{args.steps_per_group*g}')
    fig.suptitle('25 Hebbian energy-landscape evolutions (curves at 0%, 25%, 50%, 75%, 100%)', fontsize=16)
    fig.legend(axes[0,0].lines[:5], ['0%','25%','50%','75%','100%'], loc='upper center', ncol=5, bbox_to_anchor=(.5,.975))
    fig.supxlabel('Neuron activation z'); fig.supylabel('Energy (shifted per snapshot)')
    fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(out/'evolutions_25.png',dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,5.5))
    im=ax.imshow(counts,cmap='viridis',vmin=0,vmax=max(32,counts.max()))
    ax.set_xticks(range(5), VALUES);ax.set_yticks(range(5),VALUES)
    ax.set_xlabel('Input groups G');ax.set_ylabel('Target capacity N')
    ax.set_title('Actual detected minima after Hebbian learning')
    for i in range(5):
        for j in range(5):
            ax.text(j,i,str(counts[i,j]),ha='center',va='center',color='white' if counts[i,j]<15 else 'black',fontsize=12)
    fig.colorbar(im,ax=ax,label='Detected minima');fig.tight_layout()
    fig.savefig(out/'minima_heatmap.png',dpi=160);plt.close(fig)
    (out/'summary.csv').write_text('target_N,input_groups_G,detected_minima,sigma,steps\n'+'\n'.join(lines)+'\n')
    print('Actual minima (rows N, columns G):')
    print(counts)
    print('Saved results to',out)

if __name__=='__main__': main()