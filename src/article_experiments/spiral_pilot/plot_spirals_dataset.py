from pathlib import Path
import matplotlib.pyplot as plt
from spirals_multidimensional import make_spirals

# Generate the dataset
x, y = make_spirals(
    n_per_class=500,
    turns=2.0,
    noise=0.08,
    seed=203
)

# Create output directory
out = Path("results/visualization")
out.mkdir(parents=True, exist_ok=True)

# Create figure
fig, ax = plt.subplots(figsize=(6.4, 4.8))

# Plot the two classes
ax.scatter(
    x[y == 0, 0],
    x[y == 0, 1],
    color="steelblue",
    s=10,
    alpha=0.8,
    linewidths=0
)

ax.scatter(
    x[y == 1, 0],
    x[y == 1, 1],
    color="darkorange",
    s=10,
    alpha=0.8,
    linewidths=0
)

# Axis settings
ax.set_xlim(-1.7, 1.7)
ax.set_ylim(-1.7, 1.7)
ax.set_aspect("equal")

# Bold axis labels
ax.set_xlabel(r"$\mathbf{x_1}$", fontsize=14)
ax.set_ylabel(r"$\mathbf{x_2}$", fontsize=14)

# Remove tick numbers and marks
ax.set_xticks([])
ax.set_yticks([])

# Remove the black box
for spine in ax.spines.values():
    spine.set_visible(False)

fig.tight_layout()

# Save figures
fig.savefig(
    out / "two_spirals_dataset.pdf",
    bbox_inches="tight"
)

fig.savefig(
    out / "two_spirals_dataset.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"Figures saved to {out}")