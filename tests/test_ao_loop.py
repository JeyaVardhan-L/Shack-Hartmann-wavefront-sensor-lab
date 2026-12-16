import numpy as np
import pytest

from shwfs_lab import ao_loop as A
from shwfs_lab import dm as D
from shwfs_lab import metrics as M
from shwfs_lab import reconstruct as R
from shwfs_lab import turbulence as T
from shwfs_lab.config import SystemConfig

CFG = SystemConfig(r0=0.12, L0=25.0, wind_speed=10.0)
GEOM, DM, CMAT = A.build_system(CFG)
# a static, low-order, controllable aberration of about 3 rad rms
STATIC = R.coefficients_to_phase(np.random.default_rng(1).normal(size=9) * 1.2, GEOM)


def static_run(loop, n=30):
    phases = np.repeat(STATIC[None], n, axis=0)
    return A.run_loop(CFG, loop, phases, system=(GEOM, DM, CMAT))


def rms_rad(res):
    return res.rms_nm * 2 * np.pi / (CFG.wavelength * 1e9)


def test_metrics_basics():
    assert M.rad_to_nm(2 * np.pi, 500e-9) == pytest.approx(500.0)
    assert M.strehl_marechal(0.0) == 1.0
    assert M.servo_lag_variance(50.0, 50.0) == 1.0
    flat = np.zeros((GEOM.n_pix, GEOM.n_pix))
    assert M.strehl_psf(flat, GEOM.mask) == pytest.approx(1.0)
    assert M.residual_rms_rad(flat + 3.0, GEOM.mask) == 0.0  # piston is removed


def test_psf_strehl_matches_marechal_for_small_aberrations():
    from shwfs_lab.zernike import zernike
    rho, theta, _ = __import__("shwfs_lab.zernike", fromlist=["pupil_grid"]).pupil_grid(GEOM.n_pix)
    phase = 0.4 * zernike(4, rho, theta)  # 0.4 rad rms of defocus
    s = M.strehl_psf(phase, GEOM.mask)
    assert s == pytest.approx(M.strehl_marechal(0.4), abs=0.02)


def test_static_aberration_converges_geometrically_latency_1():
    loop = A.LoopConfig(gain=0.5, leak=1.0, latency=1, slope_noise_px=0.0)
    r = rms_rad(static_run(loop))
    # fixed point: error shrinks by (1 - gain) each frame until the DM fitting floor
    for k in range(1, 4):
        assert r[k + 1] / r[k] == pytest.approx(0.5, rel=0.08)
    assert r[-1] < 0.05 * r[0]


def test_latency_2_stability_boundary_matches_theory():
    # e_{k+1} = e_k - g e_{k-1}: stable for g < 1, unstable for g > 1.
    ok = static_run(A.LoopConfig(gain=0.8, leak=1.0, latency=2, slope_noise_px=0.0), 60)
    bad = static_run(A.LoopConfig(gain=1.3, leak=1.0, latency=2, slope_noise_px=0.0), 60)
    assert rms_rad(ok)[-1] < 0.1 * rms_rad(ok)[0]
    assert rms_rad(bad)[-5:].mean() > 2.0 * rms_rad(bad)[0]  # diverges until the stroke saturates


def test_leaky_integrator_steady_state():
    # e_inf / e_0 = (1 - leak) / (1 - leak + gain)  for a controllable error component
    gain, leak = 0.5, 0.9
    r = rms_rad(static_run(A.LoopConfig(gain=gain, leak=leak, latency=1, slope_noise_px=0.0), 60))
    expect = (1 - leak) / (1 - leak + gain)
    assert r[-1] / r[0] == pytest.approx(expect, rel=0.12)


def test_closed_loop_beats_open_loop_and_noise_hurts():
    base = A.LoopConfig(gain=0.5, latency=2, strehl_every=10)
    res = A.simulate(CFG, base, 160)
    assert res.rms_nm[40:].mean() < res.rms_nm_open.mean() / 5
    assert np.nanmean(res.strehl[40:]) > 5 * np.nanmean(res.strehl_open)
    noisy = A.simulate(CFG, A.LoopConfig(gain=0.5, latency=2, slope_noise_px=0.3), 160)
    assert noisy.rms_nm[40:].mean() > res.rms_nm[40:].mean()


def test_latency_and_wind_degrade_performance():
    def mean_rms(**kw):
        cfg = CFG.with_(**kw.pop("cfg", {}))
        r = A.simulate(cfg, A.LoopConfig(gain=0.5, strehl_every=1000, **kw), 120)
        return r.rms_nm[30:].mean()

    assert mean_rms(latency=2) > mean_rms(latency=1)
    slow, fast = mean_rms(cfg={"wind_speed": 5.0}), mean_rms(cfg={"wind_speed": 20.0})
    assert fast > slow


def test_saturation_with_tiny_stroke():
    small = D.make_dm(GEOM, stroke=0.05e-6)  # 1/40 of the usual stroke
    cmat = D.command_matrix(D.slope_response(small, GEOM))
    phases = np.repeat(STATIC[None], 20, axis=0)
    res = A.run_loop(CFG, A.LoopConfig(gain=0.5, latency=1, slope_noise_px=0.0), phases,
                     system=(GEOM, small, cmat))
    assert res.saturated.max() > 5
    assert res.rms_nm[-1] > 0.5 * res.rms_nm[0]  # cannot correct: needs more stroke


def test_spot_sensor_loop_runs_and_corrects():
    cfg = CFG.with_(photons_per_subap=2000.0, read_noise=1.0)
    geom, dm, cmat = A.build_system(cfg)
    phases = T.frozen_flow_series(geom.n_pix, geom.delta, 40, cfg.dt, cfg.r0, cfg.L0,
                                  wind_speed=cfg.wind_speed, seed=3)
    res = A.run_loop(cfg, A.LoopConfig(gain=0.5, sensor="spots", strehl_every=20), phases)
    assert res.rms_nm[15:].mean() < res.rms_nm_open[15:].mean() / 3
