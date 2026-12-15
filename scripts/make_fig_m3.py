"""Figure for lesson 03: turbulent wavefront -> spot field on the detector."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from shwfs_lab import turbulence as T
from shwfs_lab import wfs
from shwfs_lab.config import SystemConfig

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"


def main() -> None:
    cfg = SystemConfig(r0=0.07, photons_per_subap=800.0, read_noise=1.0)
    geom = wfs.make_geometry(cfg)
    phase = T.phase_screen(geom.n_pix, geom.delta, cfg.r0, cfg.L0, seed=4)
    phase = np.where(geom.mask, phase - phase[geom.mask].mean(), np.nan)
    frame = wfs.detector_frame(wfs.measure(np.nan_to_num(phase), geom, cfg.rng()))
    flat = wfs.detector_frame(wfs.measure(np.zeros_like(phase), geom))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    im = axes[0].imshow(phase, cmap="RdBu_r", extent=(-0.5, 0.5, -0.5, 0.5))
    axes[0].set_title(f"turbulent wavefront [rad], D/r0 = {cfg.D / cfg.r0:.0f}")
    fig.colorbar(im, ax=axes[0], shrink=0.8)
    w = geom.window
    for ax, img, title in ((axes[1], flat, "flat wavefront: spots at reference"),
                           (axes[2], frame, "turbulent: spots displaced")):
        ax.imshow(img, cmap="gray_r", vmax=img.max() * 0.7)
        ax.set_title(title)
        ticks = np.arange(0, cfg.n_subaps * w + 1, w) - 0.5
        ax.set_xticks(ticks, minor=False)
        ax.set_yticks(ticks, minor=False)
        ax.grid(color="C0", lw=0.3)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
    fig.tight_layout()
    fig.savefig(OUT / "03_spot_field.png", dpi=110)


if __name__ == "__main__":
    main()
