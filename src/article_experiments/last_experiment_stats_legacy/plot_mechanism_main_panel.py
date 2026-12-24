#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from PIL import Image

import plot_mechanism_memory as mechanism


parser = argparse.ArgumentParser()
parser.add_argument("--reference", type=Path, required=True)
args, remaining = parser.parse_known_args()

# Use the actual reference image dimensions.
DPI = 300

with Image.open(args.reference) as im:
    width_px, height_px = im.size

width_in = width_px / DPI
height_in = height_px / DPI

TARGET = "mechanism_c_omniglot_steps_evaluation_ms"


def save_aligned(fig, out, name):

    # Do not regenerate or overwrite other figures.
    if name != TARGET:
        plt.close(fig)
        return

    ax = fig.axes[0]

    # Recover the original mechanism legend.
    old_legend = fig.legends[0]

    handles = getattr(old_legend, "legend_handles", None)
    if handles is None:
        handles = old_legend.legendHandles

    labels = [t.get_text() for t in old_legend.get_texts()]
    old_legend.remove()

    # Match the reference plot geometry.
    fig.set_size_inches(5, 4.2)

    if hasattr(fig, "set_layout_engine"):
        fig.set_layout_engine(None)

    # Default Matplotlib subplot position.
    ax.set_position([0.125, 0.11, 0.775, 0.77])

    ax.set_title(
        "(c)",
        loc="left",
        fontweight="bold",
        fontsize=13,
        pad=8,
    )

    ax.legend(
        handles,
        labels,
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
    )

    ax.grid(True, alpha=0.18, linewidth=0.7)
    ax.set_axisbelow(True)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    tight = fig.get_tightbbox(renderer)

    # Preserve the plotting area's vertical position
    # while matching the reference image dimensions.
    top = tight.y1 + 0.1
    bottom = top - height_in
    left = (tight.x0 + tight.x1 - width_in) / 2

    bbox = Bbox.from_bounds(
        left, bottom, width_in, height_in
    )

    if tight.width > width_in or tight.y0 < bottom:
        print("Warning: some content may require more padding.")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    for ext in ("png", "pdf"):
        path = out / f"{TARGET}_aligned.{ext}"
        fig.savefig(
            path,
            dpi=DPI,
            bbox_inches=bbox,
            facecolor="white",
        )
        print(f"Saved: {path}")

    plt.close(fig)


# Reuse existing experimental data and plotting functions.
# Suppress unrelated figure and table outputs.
mechanism.save = save_aligned
mechanism.table = lambda *a, **kw: None

sys.argv = [sys.argv[0]] + remaining
mechanism.main()
