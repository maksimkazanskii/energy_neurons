from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap


# --------------------------------------------------
# Configuration
# --------------------------------------------------

out = Path("results/visualization")
out.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)

BLUE = "steelblue"
ORANGE = "darkorange"

WIDTH = 4
RADIUS = 0.32

fig, ax = plt.subplots(figsize=(8, 5))

ax.set_aspect("equal")
ax.axis("off")

cmap = LinearSegmentedColormap.from_list(
    "energy",
    [
        "#234f75",
        "#4682b4",
        "#91b5cf",
        "#dce8f1",
        "#f5f8fa"
    ]
)


# --------------------------------------------------
# Layer positions
# --------------------------------------------------

input_nodes = [
    (0.0, 0.65),
    (0.0, -0.65)
]

hidden1 = [
    (2.0, y)
    for y in np.linspace(1.65, -1.65, WIDTH)
]

hidden2 = [
    (4.4, y)
    for y in np.linspace(1.65, -1.65, WIDTH)
]

output_nodes = [
    (6.4, 0.65),
    (6.4, -0.65)
]


# --------------------------------------------------
# Fully connected layers
# --------------------------------------------------

def connect_layers(layer1, layer2):

    for x1, y1 in layer1:
        for x2, y2 in layer2:

            ax.plot(
                [x1, x2],
                [y1, y2],
                color="gray",
                linewidth=0.65,
                alpha=0.35,
                zorder=1
            )


connect_layers(input_nodes, hidden1)
connect_layers(hidden1, hidden2)
connect_layers(hidden2, output_nodes)


# --------------------------------------------------
# Input/output nodes
# --------------------------------------------------

def draw_standard_node(x, y, label):

    circle = Circle(
        (x, y),
        radius=0.22,
        facecolor="#e6f0f8",
        edgecolor=BLUE,
        linewidth=1.2,
        zorder=4
    )

    ax.add_patch(circle)

    ax.text(
        x, y,
        label,
        ha="center",
        va="center",
        color=BLUE,
        fontsize=12,
        zorder=5
    )


# --------------------------------------------------
# Energy Neuron
# --------------------------------------------------

def draw_energy_neuron(x, y, n_wells):

    r = RADIUS

    # Background
    circle = Circle(
        (x, y),
        r,
        facecolor="white",
        edgecolor="none",
        zorder=3
    )

    ax.add_patch(circle)

    # Local coordinate grid
    grid = np.linspace(-1, 1, 180)

    X, Y = np.meshgrid(grid, grid)

    E = np.zeros_like(X)

    # Generate a distinct schematic energy landscape
    angles = (
            np.linspace(
                0, 2 * np.pi,
                n_wells,
                endpoint=False
            )
            + rng.uniform(0, 2 * np.pi)
    )

    for angle in angles:

        distance = rng.uniform(0.25, 0.65)

        cx = distance * np.cos(angle)
        cy = distance * np.sin(angle)

        sigma = rng.uniform(0.13, 0.24)
        weight = rng.uniform(0.6, 1.2)

        E -= weight * np.exp(
            -(
                    (X - cx)**2
                    + (Y - cy)**2
            ) / (2 * sigma**2)
        )

    # Draw energy landscape inside the neuron
    image = ax.imshow(
        E,
        extent=[
            x - r, x + r,
            y - r, y + r
        ],
        origin="lower",
        cmap=cmap,
        interpolation="bilinear",
        zorder=4
    )

    image.set_clip_path(circle)

    # Energy contour lines
    contours = ax.contour(
        x + r * X,
        y + r * Y,
        E,
        levels=7,
        colors=BLUE,
        linewidths=0.35,
        alpha=0.65,
        zorder=5
    )

    contours.set_clip_path(circle)

    # Neuron outline
    outline = Circle(
        (x, y),
        r,
        facecolor="none",
        edgecolor=BLUE,
        linewidth=1.2,
        zorder=6
    )

    ax.add_patch(outline)

    # Local Hebbian plasticity arrow
    arrow = FancyArrowPatch(
        (x + 0.26, y + 0.25),
        (x + 0.32, y - 0.15),
        connectionstyle="arc3,rad=-0.65",
        arrowstyle="-|>",
        mutation_scale=9,
        color=ORANGE,
        linewidth=1.2,
        zorder=7
    )

    ax.add_patch(arrow)


# --------------------------------------------------
# Draw all neurons
# --------------------------------------------------

for i, (x, y) in enumerate(input_nodes):
    draw_standard_node(x, y, rf"$x_{i+1}$")

for (x, y), n_wells in zip(hidden1, [3, 4, 3, 5]):
    draw_energy_neuron(x, y, n_wells)

for (x, y), n_wells in zip(hidden2, [4, 3, 5, 4]):
    draw_energy_neuron(x, y, n_wells)

for i, (x, y) in enumerate(output_nodes):
    draw_standard_node(x, y, rf"$o_{i+1}$")


# --------------------------------------------------
# Layer labels
# --------------------------------------------------

ax.text(
    0, 2.45,
    "Input",
    ha="center",
    fontsize=11
)

ax.text(
    2.0, 2.45,
    "Energy Neuron layer 1",
    ha="center",
    fontsize=11
)



ax.text(
    4.4, 2.45,
    "Energy Neuron layer 2",
    ha="center",
    fontsize=11
)



ax.text(
    6.4, 2.45,
    "Output",
    ha="center",
    fontsize=11
)


# --------------------------------------------------
# Global backpropagation
# --------------------------------------------------

arrow = FancyArrowPatch(
    (6.4, -2.35),
    (2.0, -2.35),
    arrowstyle="-|>",
    mutation_scale=12,
    linewidth=1.5,
    linestyle="--",
    color=BLUE
)

ax.add_patch(arrow)

ax.text(
    4.2, -2.60,
    "Global backpropagation",
    color=BLUE,
    ha="center",
    va="center",
    fontsize=10
)


# --------------------------------------------------
# Local plasticity legend
# --------------------------------------------------

ax.annotate(
    "",
    xy=(0.15, -2.35),
    xytext=(-0.15, -2.35),
    arrowprops=dict(
        arrowstyle="-|>",
        color=ORANGE,
        linewidth=1.5
    )
)

ax.text(
    0, -2.60,
    "Local Hebbian\nplasticity",
    color=ORANGE,
    ha="center",
    va="center",
    fontsize=10
)


# --------------------------------------------------
# Save figures
# --------------------------------------------------

ax.set_xlim(-0.65, 7.05)
ax.set_ylim(-2.95, 2.75)

fig.tight_layout()

fig.savefig(
    out / "two_spirals_architecture.pdf",
    bbox_inches="tight",
    pad_inches=0.08
)

fig.savefig(
    out / "two_spirals_architecture.png",
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.08
)

plt.close(fig)

print(f"Figures saved to {out}")