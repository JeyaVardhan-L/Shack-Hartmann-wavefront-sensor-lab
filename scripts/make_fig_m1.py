"""Figures for lesson 01: phase screens, structure function, frozen-flow temporal statistics."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from shwfs_lab import turbulence as T

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"


def screens_figure() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, r0 in zip(axes, (0.05, 0.10, 0.20), strict=True):
        s = T.phase_screen(128, 0.01, r0, 25.0, seed=3)  # 1.28 m patch
        im = ax.imshow(s - s.mean(), cmap="RdBu_r", extent=(0, 1.28, 0, 1.28))
        ax.set_title(f"r0 = {r0 * 100:.0f} cm, D/r0 = {1.0 / r0:.0f}")
        ax.set_xlabel("x [m]")
        fig.colorbar(im, ax=ax, label="phase [rad]", shrink=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "01_phase_screens.png", dpi=130)
    plt.close(fig)


def structure_figure() -> None:
    n, delta, r0 = 128, 0.04, 0.1
    rng = np.random.default_rng(0)
    seps = np.array([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48])
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for L0, c in ((np.inf, "C0"), (5.0, "C1")):
        sc = np.array([T.phase_screen(n, delta, r0, L0, rng) for _ in range(150)])
        ax.loglog(seps * delta, T.structure_function(sc, seps), "o", color=c, label=f"sim L0={L0}")
        r = np.geomspace(delta, 48 * delta, 40)
        ax.loglog(r, T.structure_function_theory(r, r0, L0), "-", color=c, label="theory")
    ax.set_xlabel("separation r [m]")
    ax.set_ylabel("D(r) [rad$^2$]")
    ax.set_title("Phase structure function: simulation vs theory")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "01_structure_function.png", dpi=130)
    plt.close(fig)


def temporal_figure() -> None:
    delta, dt, r0 = 0.04, 0.004, 0.1
    lags = np.array([1, 2, 4, 8, 16, 32])
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for v, c in ((5.0, "C0"), (10.0, "C1"), (20.0, "C2")):
        d = []
        for seed in range(6):
            s = T.frozen_flow_series(16, delta, 80, dt, r0, np.inf, wind_speed=v, seed=seed)
            d.append([np.mean((s[k:] - s[:-k]) ** 2) for k in lags])
        ax.loglog(lags * dt * 1e3, np.mean(d, axis=0), "o", color=c, label=f"v = {v:.0f} m/s")
        tau = np.geomspace(dt, 32 * dt, 30)
        ax.loglog(tau * 1e3, T.structure_function_theory(v * tau, r0), "-", color=c)
    ax.set_xlabel("time lag [ms]")
    ax.set_ylabel("D$_t$($\\tau$) [rad$^2$]")
    ax.set_title("Frozen flow: D$_t(\\tau)$ = D(v$\\tau$)  (lines: theory)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "01_temporal_structure.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    screens_figure()
    structure_figure()
    temporal_figure()
