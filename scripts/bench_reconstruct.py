"""Reconstructor benchmark (zonal vs modal): accuracy, noise propagation, speed, SVD cutoff.

Run:  python scripts/bench_reconstruct.py   (called by run_benchmarks.py reconstruct)
Writes docs/figures/05_*.png and prints the tables used in lesson 05.
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from shwfs_lab import reconstruct as R
from shwfs_lab import turbulence as T
from shwfs_lab import wfs
from shwfs_lab.config import SystemConfig
from shwfs_lab.zernike import pupil_grid, zernike

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
CFG = SystemConfig(r0=0.12, L0=25.0)  # D / r0 = 8.3
GEOM = wfs.make_geometry(CFG)
NV = GEOM.n_valid


def make_data(n_screens: int = 60):
    rng = np.random.default_rng(0)
    n, d = GEOM.n_pix, GEOM.delta
    screens = [T.phase_screen(n, d, CFG.r0, CFG.L0, rng) for _ in range(n_screens)]
    true = np.array([R.phase_at_lenslets(s, GEOM) for s in screens])
    slopes = np.array([R.slope_vector(*wfs.mean_gradient(s, GEOM), GEOM) for s in screens])
    return screens, true, slopes


def mode_to_lenslet(n_modes: int) -> np.ndarray:
    """P (nv, n_modes): lenslet-centre phase of each Zernike mode 2..n+1."""
    rho, theta, _ = pupil_grid(GEOM.n_pix)
    return np.array(
        [R.phase_at_lenslets(zernike(j, rho, theta), GEOM) for j in range(2, n_modes + 2)]
    ).T


def build_methods():
    """name -> (matrix mapping slopes to lenslet phases, build seconds)."""
    methods = {}
    for name, geo in (("southwell", "southwell"), ("fried", "fried")):
        t0 = time.perf_counter()
        methods[name] = (R.zonal_reconstructor(GEOM, geo, rcond=1e-3), time.perf_counter() - t0)
    for n_modes, rcond in ((10, 1e-3), (20, 1e-3), (35, 1e-3), (54, 1e-3), (90, 0.01), (200, 0.1)):
        t0 = time.perf_counter()
        rec = R.modal_reconstructor(R.interaction_matrix(GEOM, n_modes), rcond=rcond)
        build = time.perf_counter() - t0
        methods[f"modal-{n_modes}"] = (mode_to_lenslet(n_modes) @ rec, build)
    return methods


def mean_error(rec: np.ndarray, true: np.ndarray, slopes: np.ndarray, sigma_px: float, rng):
    noisy = slopes + rng.normal(0, sigma_px / GEOM.gradient_to_shift, slopes.shape)
    est = noisy @ rec.T
    return float(np.mean([R.residual_rms(e, t) for e, t in zip(est, true, strict=True)]))


def main() -> None:
    screens, true, slopes = make_data()
    sig_true = np.mean([t.std() for t in true])
    methods = build_methods()
    rng = np.random.default_rng(5)
    sigmas = [0.0, 0.01, 0.03, 0.1, 0.3]
    print(f"signal RMS at lenslets: {sig_true:.2f} rad, D/r0 = {CFG.D / CFG.r0:.1f}")
    print("residual RMS [rad] for slope noise (px) =", sigmas, "| noise gain | build s | apply us")
    err_table = {}
    for name, (rec, build) in methods.items():
        errs = [mean_error(rec, true, slopes, s, rng) for s in sigmas]
        s0 = slopes[0]
        t0 = time.perf_counter()
        for _ in range(2000):
            rec @ s0
        apply_us = (time.perf_counter() - t0) / 2000 * 1e6
        gain = R.noise_propagation(rec) * (1 / GEOM.gradient_to_shift)  # rad per px of noise
        err_table[name] = errs
        print(f"{name:11s}", " ".join(f"{e:6.3f}" for e in errs), f"| {gain:7.3f} | {build:6.3f} |"
              f" {apply_us:6.1f}")

    # --- Figure: error vs slope noise
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, errs in err_table.items():
        axes[0].semilogx(sigmas[1:], errs[1:], "o-", label=name)
    axes[0].set_xlabel("slope (centroid) noise [px rms]")
    axes[0].set_ylabel("residual wavefront RMS [rad]")
    axes[0].set_title(f"Accuracy vs noise (signal RMS {sig_true:.1f} rad)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, which="both", alpha=0.3)

    # --- SVD cutoff sweep with 200 modes (more than the sensor can separate): cutoff matters
    a90 = R.interaction_matrix(GEOM, 200)
    p90 = mode_to_lenslet(200)
    rcs = np.logspace(-2, -0.7, 14)
    best = {}
    for sig in (0.01, 0.03, 0.1, 0.3):
        e = [mean_error(p90 @ R.modal_reconstructor(a90, rcond=r), true, slopes, sig, rng)
             for r in rcs]
        axes[1].semilogx(rcs, e, "o-", label=f"noise {sig} px")
        best[sig] = rcs[int(np.argmin(e))]
    axes[1].set_xlabel("SVD cutoff rcond (modal, 200 modes)")
    axes[1].set_ylabel("residual wavefront RMS [rad]")
    axes[1].set_title("Choosing the SVD cutoff")
    axes[1].legend()
    axes[1].grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "05_error_vs_noise.png", dpi=130)
    print("best rcond per noise level:", {k: round(float(v), 4) for k, v in best.items()})

    # --- Figure: input vs reconstructed wavefronts for one screen
    k, sigma = 3, 0.05
    s = slopes[k] + rng.normal(0, sigma / GEOM.gradient_to_shift, slopes[k].shape)
    show = {"true": true[k]}
    for name in ("southwell", "fried", "modal-35", "modal-90"):
        show[name] = methods[name][0] @ s
    vmax = np.abs(true[k]).max()
    fig, axes = plt.subplots(2, len(show), figsize=(3 * len(show), 6))
    for col, (name, v) in enumerate(show.items()):
        img = np.full(GEOM.valid.shape, np.nan)
        img[GEOM.valid] = v - v.mean()
        axes[0, col].imshow(img, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[0, col].set_title(name)
        res = np.full(GEOM.valid.shape, np.nan)
        res[GEOM.valid] = (v - v.mean()) - (true[k] - true[k].mean())
        axes[1, col].imshow(res, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[1, col].set_title(f"residual RMS {np.nanstd(res):.2f} rad")
        for ax in axes[:, col]:
            ax.axis("off")
    fig.suptitle(f"Input vs reconstructed wavefront (noise {sigma} px, range +-{vmax:.1f} rad)")
    fig.tight_layout()
    fig.savefig(OUT / "05_reconstructions.png", dpi=120)


if __name__ == "__main__":
    main()
