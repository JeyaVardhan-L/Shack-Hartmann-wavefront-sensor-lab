"""Figures for lesson 02: Zernike gallery, Noll variances (theory vs simulation), residual curve."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from shwfs_lab import turbulence as T
from shwfs_lab import zernike as Z

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"


def gallery() -> None:
    basis, mask = Z.zernike_basis(15, 96)
    fig, axes = plt.subplots(3, 5, figsize=(10, 6.2))
    for j, ax in enumerate(axes.ravel(), start=1):
        n, m = Z.noll_to_nm(j)
        img = np.where(mask, basis[j - 1], np.nan)
        ax.imshow(img, cmap="RdBu_r", vmin=-3, vmax=3)
        ax.set_title(f"j={j}  (n={n}, m={m})", fontsize=9)
        ax.axis("off")
    fig.suptitle("Noll-ordered Zernike modes")
    fig.tight_layout()
    fig.savefig(OUT / "02_zernike_gallery.png", dpi=120)
    plt.close(fig)


def variances() -> None:
    n_pix, delta, r0 = 32, 0.08, 0.2
    d_over_r0 = n_pix * delta / r0
    basis, mask = Z.zernike_basis(21, n_pix)
    rng = np.random.default_rng(1)
    a = np.array(
        [
            Z.project(T.phase_screen(64, delta, r0, np.inf, rng)[16:48, 16:48], basis, mask)
            for _ in range(600)
        ]
    )
    meas = (a**2).mean(axis=0)
    th = Z.noll_variance(21, d_over_r0)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    j = np.arange(2, 22)
    ax1.semilogy(j, th[1:], "k-o", label="Noll theory")
    ax1.semilogy(j, meas[1:], "rs", label="simulation (600 screens)")
    ax1.set_xlabel("Noll index j")
    ax1.set_ylabel("coefficient variance [rad$^2$]")
    ax1.set_title(f"Zernike variances, D/r0 = {d_over_r0:.1f}")
    ax1.legend()
    jj = np.arange(1, 60)
    res = [Z.noll_residual(int(k)) for k in jj]
    ax2.loglog(jj, res, "k-", label="Noll $\\Delta_J$")
    asym = 0.2944 * jj[3:] ** (-np.sqrt(3) / 2)
    ax2.loglog(jj[3:], asym, "b--", label="$0.2944\\,J^{-\\sqrt{3}/2}$")
    ax2.set_xlabel("number of modes removed J")
    ax2.set_ylabel("residual variance / (D/r0)$^{5/3}$")
    ax2.legend()
    ax2.set_title("What is left after correcting J modes")
    fig.tight_layout()
    fig.savefig(OUT / "02_noll_variances.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    gallery()
    variances()
