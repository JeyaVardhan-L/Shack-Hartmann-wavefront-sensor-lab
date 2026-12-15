"""Benchmarks. Usage: python scripts/run_benchmarks.py centroid | reconstruct  (more later).

centroid: RMS shift error and runtime of the four centroiders versus photon count.
"""

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from shwfs_lab import centroid as C
from shwfs_lab import wfs
from shwfs_lab.config import SystemConfig

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"


def centroid_benchmark(read_noise: float = 1.0, background: float = 0.0, n_trials: int = 1500):
    cfg = SystemConfig(read_noise=read_noise, background=background)
    geom = wfs.make_geometry(cfg)
    rng = np.random.default_rng(0)
    template = C.make_template(geom)
    photons = np.array([20, 50, 100, 200, 500, 1000, 3000, 10000])
    true = rng.uniform(-0.5, 0.5, n_trials)
    sy = rng.uniform(-0.5, 0.5, n_trials)
    gains = {"cog": C.optical_gain(geom, "cog"), "weighted_cog": 1.0, "correlation": 1.0}
    # keep each method's parameters fixed across photon levels, as a real system would
    thr = 2.0 * read_noise + background
    kw = {
        "cog": {"background": background},
        "thresholded_cog": {"threshold": thr},
        "weighted_cog": {"sigma": 1.5, "n_iter": 4, "background": background},
        "correlation": {"template": template},
    }
    gains["thresholded_cog"] = C.optical_gain(geom, "thresholded_cog", threshold=thr)
    err = {m: [] for m in C.METHODS}
    for n_ph in photons:
        clean = wfs.spots_from_shifts(true, sy, geom, flux=float(n_ph))
        noisy = wfs.add_noise(clean, cfg.with_(photons_per_subap=float(n_ph)), rng)
        for m in C.METHODS:
            x, _ = C.centroids(noisy, m, **kw[m])
            err[m].append(np.sqrt(np.mean(((x - 8) / gains[m] - true) ** 2)))
    return photons, {m: np.array(v) for m, v in err.items()}, geom, kw


def runtime(geom, kw, n_rep: int = 5) -> dict[str, float]:
    """Milliseconds to centroid one full frame (all lenslets)."""
    frame = wfs.spot_images(np.zeros((geom.n_pix, geom.n_pix)), geom)
    out = {}
    for m in C.METHODS:
        t0 = time.perf_counter()
        for _ in range(n_rep):
            C.centroids(frame, m, **kw[m])
        out[m] = (time.perf_counter() - t0) / n_rep * 1e3
    return out


def main_centroid() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for ax, (rn, bg) in zip(axes, ((1.0, 0.0), (5.0, 3.0)), strict=True):
        photons, err, geom, kw = centroid_benchmark(rn, bg)
        for m, v in err.items():
            ax.loglog(photons, np.minimum(v, 10), "o-", label=m)  # 10 px = off the chart
        ax.loglog(photons, 0.85 / np.sqrt(photons), "k:", label="reference 0.85/sqrt(N)")
        ax.set_xlabel("photons per lenslet")
        ax.set_title(f"read noise {rn:.0f} e-, background {bg:.0f} e-/px")
        ax.grid(True, which="both", alpha=0.3)
        print(f"read noise {rn}, background {bg}")
        for m, v in err.items():
            print(f"  {m:16s}", " ".join(f"{e:6.3f}" for e in v))
    axes[0].set_ylabel("RMS centroid error [px]")
    axes[0].legend()
    fig.suptitle("Centroiding error vs photon count (sub-pixel shifts in +-0.5 px)")
    fig.tight_layout()
    fig.savefig(OUT / "04_centroid_error.png", dpi=130)
    print("photons:", list(photons))
    times = {k: round(v, 2) for k, v in runtime(geom, kw).items()}
    print("runtime ms/frame (256 lenslets):", times)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "centroid"
    if which == "centroid":
        main_centroid()
    elif which == "reconstruct":
        import bench_reconstruct  # sits next to this file

        bench_reconstruct.main()
    else:
        raise SystemExit(f"unknown benchmark {which!r}")
