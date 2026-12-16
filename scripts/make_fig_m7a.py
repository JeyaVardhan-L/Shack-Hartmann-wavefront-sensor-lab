"""Figures for lesson 07 part 1: DM layout, influence function, fitting error."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from shwfs_lab import dm as D
from shwfs_lab import turbulence as T
from shwfs_lab import wfs
from shwfs_lab import zernike as Z
from shwfs_lab.config import SystemConfig

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"


def main() -> None:
    cfg = SystemConfig()
    geom = wfs.make_geometry(cfg)
    dm = D.make_dm(geom)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(0.5 * np.cos(th), 0.5 * np.sin(th), "k-", lw=1)
    edges = (np.arange(17) - 8) * cfg.subap_size
    for e in edges:
        ax.axvline(e, color="C0", lw=0.3)
        ax.axhline(e, color="C0", lw=0.3)
    ax.plot(dm.xy[:, 0], dm.xy[:, 1], "r.", ms=5)
    ax.set_aspect("equal")
    ax.set_title(f"{dm.n_act} actuators (red) at lenslet corners")
    ax.set_xlabel("x [m]")
    r = np.linspace(-3, 3, 200)
    for c in (0.05, 0.15, 0.3):
        axes[1].plot(r, D.gaussian_influence(r, c), label=f"coupling {c}")
    axes[1].set_xlabel("distance / actuator pitch")
    axes[1].set_ylabel("influence")
    axes[1].set_title("Gaussian influence function")
    axes[1].legend()
    d = cfg.subap_size
    r0s = np.geomspace(0.04, 0.4, 8)
    rng = np.random.default_rng(0)
    var = []
    for r0 in r0s:
        v = []
        for _ in range(8):
            ph = T.phase_screen(geom.n_pix, geom.delta, r0, 25.0, rng)
            res = (ph - D.dm_phase(dm, D.fit_to_surface(ph, dm, geom))[0])[geom.mask]
            v.append((res - res.mean()).var())
        var.append(np.mean(v))
    var = np.array(var)
    axes[2].loglog(d / r0s, var, "o", label="simulated DM fit")
    mu = np.mean(var / (d / r0s) ** (5 / 3))
    axes[2].loglog(d / r0s, mu * (d / r0s) ** (5 / 3), "-", label=f"{mu:.2f} (d/r0)^(5/3)")
    noll = [Z.noll_residual(dm.n_act, 1.0 / r0) for r0 in r0s]
    axes[2].loglog(d / r0s, noll, "k--", label=f"Noll, {dm.n_act} Zernike modes removed")
    axes[2].set_xlabel("d / r0")
    axes[2].set_ylabel("residual variance [rad$^2$]")
    axes[2].set_title("DM fitting error")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(OUT / "07_dm_basics.png", dpi=120)
    print("fitting coefficient mu =", round(float(mu), 3))
    # example fit
    ph = T.phase_screen(geom.n_pix, geom.delta, 0.1, 25.0, seed=5)
    fit = D.dm_phase(dm, D.fit_to_surface(ph, dm, geom))[0]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    vmax = np.abs(ph[geom.mask] - ph[geom.mask].mean()).max()
    for ax, img, t in zip(axes, (ph, fit, ph - fit), ("turbulence", "DM fit", "residual"),
                          strict=True):
        im = np.where(geom.mask, img - img[geom.mask].mean(), np.nan)
        ax.imshow(im, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(f"{t}  (rms {np.nanstd(im):.2f} rad)")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "07_dm_fit_example.png", dpi=120)


if __name__ == "__main__":
    main()
