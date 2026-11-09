import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from pathlib import Path

rng = np.random.default_rng(7)
out = Path('energy_evolution_results')
out.mkdir(exist_ok=True)
centers = np.linspace(-2.4, 2.4, 97)
sigma, kappa = 0.24, 0.22
eta, decay = 0.018, 0.002
zgrid = np.linspace(-2.6, 2.6, 1801)
levels = np.array([-1.65, -0.55, 0.65, 1.75])
steps = [0, 50, 100, 200, 400, 600, 900, 1200]

def phi(z):
    return np.exp(-0.5 * ((np.asarray(z)[..., None] - centers) / sigma) ** 2)

def energy(z, weights):
    return 0.5 * kappa * np.asarray(z) ** 2 - phi(z) @ weights

weights = np.zeros_like(centers)
snapshots = {0: weights.copy()}
for t in range(1, max(steps) + 1):
    u = rng.choice(levels) + rng.normal(0, 0.065)
    activity = phi(u).ravel()
    weights = (1 - decay) * weights + eta * activity * activity
    if t in steps:
        snapshots[t] = weights.copy()

curves = {t: energy(zgrid, w) for t, w in snapshots.items()}
ymin = min(float(v.min()) for v in curves.values())
ymax = max(float(v.max()) for v in curves.values())
pad = (ymax - ymin) * 0.06

fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), sharex=True, sharey=True)
for ax, t in zip(axes.flat, steps):
    curve = curves[t]
    minima, _ = find_peaks(-curve, prominence=0.08)
    ax.plot(zgrid, curve, lw=2)
    ax.scatter(zgrid[minima], curve[minima], s=24, color='green', zorder=3)
    for x in levels:
        ax.axvline(x, ls='--', alpha=0.2, color='gray')
    ax.set_title(f'{t} presentations | {len(minima)} valleys')
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.grid(alpha=0.15)
for ax in axes[-1]: ax.set_xlabel('Activation z')
for ax in axes[:, 0]: ax.set_ylabel('Energy E(z)')
fig.suptitle('One neuron: energy landscape during Hebbian-like learning', fontsize=15)
fig.tight_layout()
fig.savefig(out / 'energy_snapshots.png', dpi=170)

fig2, ax = plt.subplots(figsize=(10, 5.5))
for t in steps:
    ax.plot(zgrid, curves[t], label=f'{t} steps', lw=1.8)
for x in levels:
    ax.axvline(x, ls='--', alpha=0.18, color='gray')
ax.set(xlabel='Activation z', ylabel='Energy E(z)', title='Energy landscape evolution — overlaid curves')
ax.legend(ncol=2)
ax.grid(alpha=0.15)
fig2.tight_layout()
fig2.savefig(out / 'energy_overlay.png', dpi=170)

for t in steps:
    minima, _ = find_peaks(-curves[t], prominence=0.08)
    print(f'{t:4d} steps: {len(minima)} detected valleys, positions={np.round(zgrid[minima], 3)}')
print(f'Saved plots to {out.resolve()}')
