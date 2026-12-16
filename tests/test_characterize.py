import numpy as np
import pytest

from shwfs_lab import centroid as C
from shwfs_lab import characterize as Ch
from shwfs_lab import reconstruct as R
from shwfs_lab import turbulence as T
from shwfs_lab import wfs
from shwfs_lab import zernike as Z
from shwfs_lab.config import SystemConfig


def synth_slopes(r0, L0, n_screens, seed=1, n_modes=35):
    cfg = SystemConfig(r0=r0, L0=L0)
    g = wfs.make_geometry(cfg)
    rng = np.random.default_rng(seed)
    rec = R.modal_reconstructor(R.interaction_matrix(g, n_modes))
    gx, gy, co = [], [], []
    for _ in range(n_screens):
        x, y = wfs.mean_gradient(T.phase_screen(g.n_pix, g.delta, r0, L0, rng), g)
        gx.append(np.where(g.valid, x, np.nan))
        gy.append(np.where(g.valid, y, np.nan))
        co.append(rec @ R.slope_vector(x, y, g))
    return cfg, g, np.array(gx), np.array(gy), np.array(co)


@pytest.fixture(scope="module")
def mild():  # D/r0 = 10, L0 = 25 m
    return synth_slopes(0.10, 25.0, 70)


@pytest.fixture(scope="module")
def strong():  # D/r0 = 16.7, L0 = 10 m
    return synth_slopes(0.06, 10.0, 70, seed=2)


def test_seeing_formula():
    assert Ch.seeing_fwhm_arcsec(0.10, 500e-9) == pytest.approx(1.01, abs=0.01)
    assert Ch.seeing_fwhm_arcsec(0.10, 500e-9, 25.0) < Ch.seeing_fwhm_arcsec(0.10, 500e-9)


def test_zernike_variance_integral_matches_noll_table():
    noll = Z.noll_variance(22)
    for j in (2, 4, 7, 11, 22):
        assert Z.zernike_variance_vk(j, 1.0) == pytest.approx(noll[j - 1], rel=0.003)
    assert Z.zernike_variance_vk(2, 1.0, 1 / 25) < 0.6 * Z.zernike_variance_vk(2, 1.0)


@pytest.mark.parametrize("fixture,L0", [("mild", 25.0), ("strong", 10.0)])
def test_slope_model_recovers_r0(fixture, L0, request):
    cfg, g, gx, gy, _ = request.getfixturevalue(fixture)
    var = Ch.differential_slope_variances(gx, gy, g.valid)
    r0, _ = Ch.r0_l0_from_slopes(var, cfg.subap_size, fit_l0=False, L0_known=L0)
    assert r0 == pytest.approx(cfg.r0, rel=0.04)
    r0_free, _ = Ch.r0_l0_from_slopes(var, cfg.subap_size)  # L0 unknown: r0 barely changes
    assert r0_free == pytest.approx(cfg.r0, rel=0.06)


def test_dimm_formula_is_close_but_worse_than_the_model(mild):
    cfg, g, gx, gy, _ = mild
    var = Ch.differential_slope_variances(gx, gy, g.valid)
    dimm = Ch.r0_dimm(var, cfg.subap_size, cfg.wavelength)
    fit, _ = Ch.r0_l0_from_slopes(var, cfg.subap_size, fit_l0=False, L0_known=25.0)
    assert dimm == pytest.approx(cfg.r0, rel=0.2)
    assert abs(dimm / cfg.r0 - 1) > abs(fit / cfg.r0 - 1)  # DIMM ignores L0 and lenslet shape


def test_zernike_r0_estimate(mild, strong):
    for cfg, _, _, _, co in (mild, strong):
        est = Ch.r0_from_zernike(co, cfg.D, L0=cfg.L0)
        assert est == pytest.approx(cfg.r0, rel=0.12)


def test_l0_from_tilt(mild):
    cfg, _, _, _, co = mild
    est = Ch.l0_from_zernike(co, cfg.D, cfg.r0)
    assert 15.0 < est < 40.0  # true 25 m
    cfg2, _, _, _, co2 = synth_slopes(0.10, np.inf, 70, seed=4)
    assert Ch.l0_from_zernike(co2, cfg2.D, cfg2.r0) > 100.0


def test_noise_subtraction():
    cfg, g, gx, gy, _ = synth_slopes(0.10, 25.0, 40, seed=5)
    sigma = 8.0  # rad/m of white slope noise (about 0.16 px)
    rng = np.random.default_rng(0)
    ngx, ngy = gx + rng.normal(0, sigma, gx.shape), gy + rng.normal(0, sigma, gy.shape)
    raw = Ch.r0_l0_from_slopes(Ch.differential_slope_variances(ngx, ngy, g.valid),
                               cfg.subap_size, False, 25.0)[0]
    fixed = Ch.r0_l0_from_slopes(
        Ch.differential_slope_variances(ngx, ngy, g.valid, noise_var=sigma**2),
        cfg.subap_size, False, 25.0)[0]
    assert abs(fixed / cfg.r0 - 1) < 0.05 < abs(raw / cfg.r0 - 1)


def test_characterize_static(strong):
    cfg, g, gx, gy, co = strong
    out = Ch.characterize_static(gx, gy, g.valid, co, cfg.D, cfg.wavelength)
    assert out["r0"] == pytest.approx(cfg.r0, rel=0.06)
    assert 5.0 < out["L0"] < 25.0  # true 10 m, only loosely constrained
    assert out["seeing_arcsec"] == pytest.approx(
        Ch.seeing_fwhm_arcsec(cfg.r0, cfg.wavelength, cfg.L0), rel=0.2)


def test_end_to_end_from_noisy_spot_images():
    cfg = SystemConfig(r0=0.10, L0=25.0, photons_per_subap=2000.0, read_noise=1.0)
    g = wfs.make_geometry(cfg)
    tmpl = C.make_template(g)
    ref = C.reference_centroids(g, "correlation", template=tmpl)
    rng = np.random.default_rng(9)
    gx, gy = [], []
    for _ in range(40):
        phase = T.phase_screen(g.n_pix, g.delta, cfg.r0, cfg.L0, rng)
        sx, sy = C.shifts(wfs.measure(phase, g, rng), ref, "correlation", template=tmpl)
        x, y = R.shifts_to_gradient(sx, sy, g)
        gx.append(np.where(g.valid, x, np.nan))
        gy.append(np.where(g.valid, y, np.nan))
    var = Ch.differential_slope_variances(np.array(gx), np.array(gy), g.valid)
    r0, _ = Ch.r0_l0_from_slopes(var, cfg.subap_size, False, 25.0)
    assert r0 == pytest.approx(cfg.r0, rel=0.2)
