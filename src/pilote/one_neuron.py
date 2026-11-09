
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

rng = np.random.default_rng(7)

# Neuron configuration
centers = np.linspace(-2.4, 2.4, 97)
sigma = 0.24
zgrid = np.linspace(-2.6, 2.6, 1801)

# Four recurring input activation levels
train_levels = np.array([-1.65, -0.55, 0.65, 1.75])

# Learnable landscape weights
weights = np.zeros_like(centers)

eta = 0.018       # Hebbian learning rate
decay = 0.002     # Weight decay
kappa = 0.22      # Quadratic confinement

snapshots = {0: weights.copy()}


def phi(z):
    """Local Gaussian activity features."""
    return np.exp(
        -0.5 * ((np.asarray(z)[..., None] - centers) / sigma) ** 2
    )


def energy(z, w):
    """Energy of one neuron."""
    return 0.5 * kappa * np.asarray(z) ** 2 - phi(z) @ w


# Hebbian-like learning
for t in range(1, 1201):
    u = rng.choice(train_levels) + rng.normal(0, 0.065)

    # External input clamps neuron near z = u.
    pre = phi(u).ravel()
    post = phi(u).ravel()

    # Local coactivity learning; no gradient-based weight training
    weights = (1 - decay) * weights + eta * pre * post

    if t in (100, 300, 600, 1200):
        snapshots[t] = weights.copy()


# Visualize energy evolution
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

for t, w in snapshots.items():
    e = energy(zgrid, w)
    axes[0].plot(
        zgrid,
        e - e.min(),
        label=f"{t} presentations"
    )

axes[0].set(
    xlabel="Activation z",
    ylabel="Energy (shifted per curve)",
    title="Hebbian reshaping of one neuron"
)
axes[0].legend(fontsize=8)

for a in train_levels:
    axes[0].axvline(a, color="gray", alpha=0.18, ls="--")


# Detect final energy minima
final = energy(zgrid, weights)
minima, _ = find_peaks(-final, prominence=0.08)

axes[1].plot(zgrid, final, color="tab:blue")
axes[1].scatter(
    zgrid[minima],
    final[minima],
    color="tab:green",
    zorder=3,
    label="Local minima"
)

for a in train_levels:
    axes[1].axvline(a, color="gray", alpha=0.2, ls="--")

axes[1].set(
    xlabel="Activation z",
    ylabel="Energy",
    title=f"Final landscape: {len(minima)} detected minima"
)
axes[1].legend()

fig.tight_layout()
fig.savefig("landscape.png", dpi=180)

print("Detected minima:", np.round(zgrid[minima], 3))
print("Training levels:", train_levels)
