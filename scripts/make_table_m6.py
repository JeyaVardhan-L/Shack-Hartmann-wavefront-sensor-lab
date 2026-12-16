"""Accuracy table for lesson 06: r0, seeing, tau0, wind speed/direction versus the simulator truth.

Each row is one 400-frame (0.4 s at 1 kHz) frozen-flow series with 0.03 px of centroid-like
slope noise added. Prints a markdown table.
"""

import numpy as np

from shwfs_lab import characterize as Ch
from shwfs_lab import reconstruct as R
from shwfs_lab import temporal as Tp
from shwfs_lab import turbulence as T
from shwfs_lab import wfs
from shwfs_lab.config import SystemConfig

SETTINGS = [  # r0 [m], L0 [m], wind speed [m/s], direction [deg]
    (0.06, 10.0, 8.0, 30.0),
    (0.10, 25.0, 10.0, 0.0),
    (0.10, 25.0, 20.0, 135.0),
    (0.15, 50.0, 5.0, -90.0),
    (0.08, 15.0, 15.0, 60.0),
    (0.12, 25.0, 30.0, 200.0),
]


def run(r0, L0, v, wdir_deg, n=400, seed=1):
    cfg = SystemConfig(r0=r0, L0=L0, wind_speed=v, wind_dir=np.radians(wdir_deg))
    g = wfs.make_geometry(cfg)
    ph = T.frozen_flow_series(g.n_pix, g.delta, n, cfg.dt, r0, L0, wind_speed=v,
                              wind_dir=np.radians(wdir_deg), seed=seed)
    rng = np.random.default_rng(seed)
    sigma = 0.03 / g.gradient_to_shift  # rad/m
    gx, gy, co = [], [], []
    rec = R.modal_reconstructor(R.interaction_matrix(g, 35))
    for p in ph:
        x, y = wfs.mean_gradient(p, g)
        x, y = x + rng.normal(0, sigma, x.shape), y + rng.normal(0, sigma, y.shape)
        gx.append(np.where(g.valid, x, np.nan))
        gy.append(np.where(g.valid, y, np.nan))
        co.append(rec @ R.slope_vector(x, y, g))
    gx, gy, co = np.array(gx), np.array(gy), np.array(co)
    var = Ch.differential_slope_variances(gx, gy, g.valid, noise_var=sigma**2)
    r0_est, _ = Ch.r0_l0_from_slopes(var, cfg.subap_size)
    L0_est = Ch.l0_from_zernike(co, cfg.D, r0_est)
    r0_est, _ = Ch.r0_l0_from_slopes(var, cfg.subap_size, False, L0_est)
    v_est, dir_est = Tp.wind_from_slopes(gx, gy, g.valid, cfg.dt, cfg.subap_size)
    return cfg, r0_est, L0_est, v_est, np.degrees(dir_est)


def main() -> None:
    print("| true r0 [m] | est r0 | true L0 | est L0 | seeing true / est ['] | v true / est [m/s] "
          "| dir true / est [deg] | tau0 true / est [ms] | f_G true / est [Hz] |")
    print("|---|---|---|---|---|---|---|---|---|")
    for row in SETTINGS:
        cfg, r0e, L0e, ve, de = run(*row)
        r0, L0, v, wd = row
        see_t = Ch.seeing_fwhm_arcsec(r0, cfg.wavelength, L0)
        see_e = Ch.seeing_fwhm_arcsec(r0e, cfg.wavelength, L0e)
        dd = (de - wd + 180) % 360 - 180
        print(f"| {r0} | {r0e:.3f} | {L0} | {L0e:.0f} | {see_t:.2f} / {see_e:.2f} | "
              f"{v} / {ve:.1f} | {wd:.0f} / {de:.0f} ({dd:+.1f}) | "
              f"{Tp.tau0(r0, v) * 1e3:.2f} / {Tp.tau0(r0e, ve) * 1e3:.2f} | "
              f"{Tp.greenwood_frequency(r0, v):.0f} / {Tp.greenwood_frequency(r0e, ve):.0f} |")


if __name__ == "__main__":
    main()
