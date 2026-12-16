"""Closed-loop AO demo: time series, gain/wind sweep, latency, and a GIF of the PSF.

Usage: python scripts/run_ao_loop.py [series|sweep|gif|all]
Writes docs/figures/07_loop_timeseries.png, 07_gain_wind_sweep.png, 07_ao_loop.gif.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from shwfs_lab import ao_loop as A
from shwfs_lab import metrics as M
from shwfs_lab import temporal as Tp
from shwfs_lab.config import SystemConfig

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
CFG = SystemConfig(r0=0.12, L0=25.0, wind_speed=10.0)  # D / r0 = 8.3, seeing about 0.84"


def series() -> None:
    res = A.simulate(CFG, A.LoopConfig(gain=0.5, latency=2), 300)
    t = np.arange(300) * CFG.dt * 1e3
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(t, res.rms_nm_open, label="open loop")
    axes[0].plot(t, res.rms_nm, label="closed loop (gain 0.5, 2 frames latency)")
    axes[0].set_ylabel("residual RMS [nm]")
    axes[0].set_yscale("log")
    axes[0].legend()
    axes[1].plot(t, res.strehl_open, label="open loop")
    axes[1].plot(t, res.strehl, label="closed loop")
    axes[1].set_ylabel("Strehl (PSF peak)")
    axes[1].set_xlabel("time [ms]")
    axes[1].legend()
    fig.suptitle(f"AO loop, r0 = {CFG.r0} m, wind {CFG.wind_speed:.0f} m/s, 1 kHz")
    fig.tight_layout()
    fig.savefig(OUT / "07_loop_timeseries.png", dpi=120)
    m = slice(60, None)
    print(f"open  : rms {res.rms_nm_open.mean():.0f} nm, Strehl {res.strehl_open.mean():.3f}")
    print(f"closed: rms {res.rms_nm[m].mean():.0f} nm, Strehl {res.strehl[m].mean():.3f}"
          f" (Marechal {M.strehl_marechal(res.rms_nm[m].mean() * 2 * np.pi / 500):.3f})")


def sweep() -> None:
    gains = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
    winds = [5.0, 10.0, 20.0, 30.0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    print("closed-loop residual RMS [nm] (rows: wind m/s, cols: gain", gains, ")")
    best = {}
    for v in winds:
        cfg = CFG.with_(wind_speed=v)
        rms = []
        for g in gains:
            r = A.simulate(cfg, A.LoopConfig(gain=g, latency=2, strehl_every=1000), 200)
            rms.append(r.rms_nm[40:].mean())
        axes[0].plot(gains, rms, "o-", label=f"wind {v:.0f} m/s")
        best[v] = gains[int(np.argmin(rms))]
        print(f"{v:5.0f}", " ".join(f"{x:6.1f}" for x in rms))
    open_rms = A.simulate(CFG, A.LoopConfig(strehl_every=1000), 60, closed=False).rms_nm.mean()
    axes[0].axhline(open_rms, color="k", ls=":", label="open loop")
    axes[0].set_xlabel("integrator gain")
    axes[0].set_ylabel("residual RMS [nm]")
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Gain and wind (latency 2 frames)")
    print("best gain per wind:", best, "| open-loop rms", round(open_rms))
    # servo-lag check: temporal error variance grows as v^(5/3) (Greenwood)
    base = A.simulate(CFG.with_(wind_speed=0.0), A.LoopConfig(gain=0.5, strehl_every=1000), 200)
    floor = (base.rms_nm[40:] ** 2).mean()
    vs = np.array([5.0, 10.0, 20.0, 30.0])
    temporal = []
    for v in vs:
        r = A.simulate(CFG.with_(wind_speed=v), A.LoopConfig(gain=0.5, strehl_every=1000), 200)
        temporal.append((r.rms_nm[40:] ** 2).mean() - floor)
    temporal = np.array(temporal)
    axes[1].loglog(vs, temporal, "o-", label="simulated (total - wind-0 floor)")
    axes[1].loglog(vs, temporal[1] * (vs / 10.0) ** (5 / 3), "k--", label="$v^{5/3}$")
    axes[1].set_xlabel("wind speed [m/s]")
    axes[1].set_ylabel("temporal error variance [nm$^2$]")
    axes[1].set_title("Servo-lag error vs wind")
    axes[1].legend()
    print("temporal variance [nm^2] vs wind", vs, np.round(temporal), "floor", round(floor))
    print("f_G [Hz]:", [round(Tp.greenwood_frequency(CFG.r0, v)) for v in vs])
    fig.tight_layout()
    fig.savefig(OUT / "07_gain_wind_sweep.png", dpi=120)


def gif() -> None:
    frames = tuple(range(40, 100, 3))
    res = A.simulate(CFG, A.LoopConfig(gain=0.5, latency=2), 110, snapshot_frames=frames)
    geom = A.build_system(CFG)[0]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3))
    c = 64
    for ax, title in zip(axes, ("turbulence [rad]", "residual after DM [rad]",
                                "PSF uncorrected", "PSF corrected"), strict=True):
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    def draw(i):
        k = frames[i]
        turb, resid = res.snapshots[k]
        for ax in axes:
            for im in list(ax.images):
                im.remove()
        pt = np.where(geom.mask, turb - turb[geom.mask].mean(), np.nan)
        pr = np.where(geom.mask, resid - resid[geom.mask].mean(), np.nan)
        axes[0].imshow(pt, cmap="RdBu_r", vmin=-10, vmax=10)
        axes[1].imshow(pr, cmap="RdBu_r", vmin=-10, vmax=10)
        for ax, ph in ((axes[2], turb), (axes[3], resid)):
            p = M.psf(ph, geom.mask)
            n = p.shape[0] // 2
            ax.imshow(np.log10(np.maximum(p[n - c : n + c, n - c : n + c], 1e-5)),
                      cmap="inferno", vmin=-4, vmax=0)
        fig.suptitle(f"t = {k} ms   Strehl {res.strehl_open[k]:.2f} -> {res.strehl[k]:.2f}",
                     fontsize=10)
        return []

    anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    anim.save(OUT / "07_ao_loop.gif", writer=PillowWriter(fps=5), dpi=70)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in (("series", series), ("sweep", sweep), ("gif", gif)):
        if which in (name, "all"):
            fn()
