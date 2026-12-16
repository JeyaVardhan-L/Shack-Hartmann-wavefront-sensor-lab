import numpy as np
import pytest

from shwfs_lab import temporal as Tp
from shwfs_lab import turbulence as T
from shwfs_lab import wfs
from shwfs_lab.config import SystemConfig


def slope_series(r0, L0, v, wind_dir, n=260, seed=1, dt=1e-3):
    cfg = SystemConfig(r0=r0, L0=L0, wind_speed=v, wind_dir=wind_dir, frame_rate=1 / dt)
    g = wfs.make_geometry(cfg)
    phases = T.frozen_flow_series(g.n_pix, g.delta, n, dt, r0, L0, wind_speed=v,
                                  wind_dir=wind_dir, seed=seed)
    gx, gy = np.empty((n, 16, 16)), np.empty((n, 16, 16))
    for k, p in enumerate(phases):
        gx[k], gy[k] = wfs.mean_gradient(p, g)
    return cfg, g, gx, gy


def test_tau0_definition_matches_simulated_phase():
    # D(tau0) must be 1 rad^2 for one pupil point: 6.88 (v tau0 / r0)^(5/3) = 1.
    r0, v, dt = 0.1, 10.0, 1e-3
    t0 = Tp.tau0(r0, v)
    assert t0 == pytest.approx(3.14e-3, rel=0.01)
    d = []
    for seed in range(50):  # D at small lags is dominated by few modes: needs many screens
        ph = T.frozen_flow_series(16, 1 / 128, 40, dt, r0, np.inf, wind_speed=v, seed=seed)
        d.append([np.mean((ph[k:] - ph[:-k]) ** 2) for k in (3, 4)])
    d = np.mean(d, axis=0)
    at_tau0 = np.interp(t0 / dt, [3, 4], d)
    assert at_tau0 == pytest.approx(1.0, rel=0.12)


def test_greenwood_and_effective_speed():
    assert Tp.greenwood_frequency(0.1, 10.0) == pytest.approx(42.7)
    assert Tp.greenwood_frequency(0.1, 10.0) * Tp.tau0(0.1, 10.0) == pytest.approx(0.134, abs=0.001)
    assert Tp.effective_wind_speed([1.0], [7.0]) == pytest.approx(7.0)
    v = Tp.effective_wind_speed([0.5, 0.5], [5.0, 20.0])
    assert 12.5 < v < 20.0  # weighted towards the fast layer (power 5/3 on the speed)


@pytest.mark.parametrize("v,wdir_deg", [(10.0, 0.0), (5.0, 45.0), (20.0, 135.0)])
def test_wind_from_correlation(v, wdir_deg):
    wdir = np.radians(wdir_deg)
    cfg, g, gx, gy = slope_series(0.10, 25.0, v, wdir)
    est_v, est_dir = Tp.wind_from_slopes(gx, gy, g.valid, cfg.dt, cfg.subap_size)
    assert est_v == pytest.approx(v, rel=0.08)
    diff = np.degrees(np.angle(np.exp(1j * (est_dir - wdir))))
    assert abs(diff) < 3.0


def test_wind_with_noisy_slopes():
    cfg, g, gx, gy = slope_series(0.10, 25.0, 10.0, np.radians(-90.0), seed=3)
    rng = np.random.default_rng(0)
    sigma = 0.05 / g.gradient_to_shift  # 0.05 px centroid noise in rad/m
    est_v, est_dir = Tp.wind_from_slopes(gx + rng.normal(0, sigma, gx.shape),
                                         gy + rng.normal(0, sigma, gy.shape),
                                         g.valid, cfg.dt, cfg.subap_size)
    assert est_v == pytest.approx(10.0, rel=0.12)
    assert abs(np.degrees(est_dir) + 90) < 5


def test_speed_from_temporal_structure_function():
    cfg, g, gx, gy = slope_series(0.10, 25.0, 10.0, np.radians(45.0), seed=2)
    v = Tp.speed_from_temporal_slopes(gx, gy, g.valid, cfg.dt, cfg.subap_size, 0.10, 25.0,
                                      np.radians(45.0))
    assert v == pytest.approx(10.0, rel=0.12)


def test_slope_correlation_peak_moves_with_lag():
    cfg, g, gx, gy = slope_series(0.10, 25.0, 15.0, 0.0, n=200, seed=4)
    corr = Tp.slope_crosscorr(gx, gy, g.valid, [2, 6], max_off=4)
    (dx2, _), (dx6, dy6) = (Tp._peak(c, 4) for c in corr)
    expected = 15.0 * cfg.dt / cfg.subap_size  # lenslets per frame
    assert dx2 == pytest.approx(2 * expected, abs=0.2)
    assert dx6 == pytest.approx(6 * expected, abs=0.3) and abs(dy6) < 0.2
