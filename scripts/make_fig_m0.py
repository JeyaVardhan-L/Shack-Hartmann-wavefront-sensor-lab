"""Draw the SH-WFS concept diagram for lesson 00 -> docs/figures/00_shwfs_concept.png."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures" / "00_shwfs_concept.png"


def main() -> None:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    ys = np.linspace(0.8, 3.4, 5)
    # distorted wavefront (left) and flat reference (dashed)
    yy = np.linspace(0.5, 3.7, 200)
    ax.plot(1.2 + 0.25 * np.sin(2.2 * yy) + 0.12 * np.sin(5 * yy), yy, "C3", lw=2.5)
    ax.plot(np.full_like(yy, 1.2), yy, "k--", lw=1)
    ax.text(1.2, 3.95, "distorted\nwavefront", ha="center", fontsize=9)
    for y in ys:
        ax.annotate(
            "", xy=(3.6, y), xytext=(1.6, y), arrowprops={"arrowstyle": "->", "color": "gray"}
        )
    # microlens array
    for y in ys:
        ax.add_patch(Rectangle((3.6, y - 0.22), 0.25, 0.44, fc="C0", alpha=0.5, ec="C0"))
    ax.text(3.72, 3.95, "microlens\narray", ha="center", fontsize=9)
    # focused rays and spots on detector
    shifts = [0.15, -0.1, 0.2, -0.15, 0.05]
    for y, s in zip(ys, shifts, strict=True):
        ax.plot([3.85, 7.0], [y, y + s], color="C1", lw=1.2)
        ax.plot([3.85, 7.0], [y + 0.12, y + s], color="C1", lw=0.6, alpha=0.5)
        ax.plot([3.85, 7.0], [y - 0.12, y + s], color="C1", lw=0.6, alpha=0.5)
        ax.plot(7.0, y, "x", color="gray")
        ax.add_patch(Circle((7.0, y + s), 0.06, color="C3"))
    ax.add_patch(Rectangle((6.95, 0.5), 0.1, 3.2, fc="k", alpha=0.15))
    ax.text(7.0, 3.95, "detector", ha="center", fontsize=9)
    label = "spot shift\n$\\Delta y \\approx f\\,\\partial W/\\partial y$"
    ax.text(7.35, 2.1, label, fontsize=10, va="center")
    ax.text(5.2, 0.15, "lenslet focal length f", ha="center", fontsize=9, color="C1")
    ax.set_title("Shack-Hartmann wavefront sensor: local tilt becomes spot displacement")
    fig.savefig(OUT, dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
