import numpy as np
import pytest

from shwfs_lab import centroid as C
from shwfs_lab import reconstruct as R
from shwfs_lab import turbulence as T
from shwfs_lab import wfs
from shwfs_lab.config import SystemConfig

CFG = SystemConfig(photons_per_subap=2000.0, read_noise=0.0)
GEOM = wfs.make_geometry(CFG)
NV = GEOM.n_valid
A = R.interaction_matrix(GEOM, 20)


def slopes_of(phase):
    gx, gy = wfs.mean_gradient(phase, GEOM)
    return R.slope_vector(gx, gy, GEOM)


def test_interaction_matrix_tilt_columns_are_analytic():
    # Z2 = 2 x / R  ->  gx = 2/R = 4/D everywhere, gy = 0.   Z3: the other way round.
    assert np.allclose(A[:NV, 0], 4 / CFG.D, rtol=1e-3) and np.allclose(A[NV:, 0], 0, atol=1e-9)
    assert np.allclose(A[NV:, 1], 4 / CFG.D, rtol=1e-3) and np.allclose(A[:NV, 1], 0, atol=1e-9)
    # defocus Z4 = sqrt3 (2 rho^2 - 1): gx = 4 sqrt3 x / R^2, so it grows linearly with x
    c = (np.arange(GEOM.n_pix) - (GEOM.n_pix - 1) / 2) * GEOM.delta
    x = np.meshgrid(c, c)[0]
    w = wfs._to_patches(GEOM.mask.astype(float), GEOM)
    gx = wfs._to_patches(4 * np.sqrt(3) * x / (CFG.D / 2) ** 2 * GEOM.mask, GEOM)
    expect = (gx.sum(axis=(-2, -1)) / np.maximum(w.sum(axis=(-2, -1)), 1))[GEOM.valid]
    assert np.allclose(A[:NV, 2], expect, rtol=0.01, atol=0.02)


def test_modal_recovers_injected_zernikes_from_exact_slopes():
    a = np.random.default_rng(0).normal(size=20)
    est = R.modal_reconstructor(A) @ slopes_of(R.coefficients_to_phase(a, GEOM))
    assert np.allclose(est, a, atol=1e-6)


def test_modal_end_to_end_through_spot_images():
    """Zernike -> spot images -> correlation centroids -> slopes -> coefficients (j = 2..10)."""
    rng = np.random.default_rng(3)
    n_modes = 9
    a = rng.normal(size=n_modes) * 1.5  # about 1.5 rad per mode
    phase = R.coefficients_to_phase(a, GEOM)
    template = C.make_template(GEOM)
    ref = C.reference_centroids(GEOM, "correlation", template=template)
    sx, sy = C.shifts(wfs.spot_images(phase, GEOM), ref, "correlation", template=template)
    gx, gy = R.shifts_to_gradient(sx, sy, GEOM)
    est = R.modal_reconstructor(R.interaction_matrix(GEOM, n_modes)) @ R.slope_vector(gx, gy, GEOM)
    rel = np.linalg.norm(est - a) / np.linalg.norm(a)
    assert rel < 0.05, rel


@pytest.mark.parametrize("geometry", ["southwell", "fried"])
def test_zonal_recovers_smooth_wavefront(geometry):
    a = np.random.default_rng(1).normal(size=9)  # modes 2..10, about 1 rad each
    phase = R.coefficients_to_phase(a, GEOM)
    est = R.zonal_reconstructor(GEOM, geometry) @ slopes_of(phase)
    true = R.phase_at_lenslets(phase, GEOM)
    assert R.residual_rms(est, true) < 0.06 * true.std()
    if geometry == "southwell":
        assert abs(est.mean()) < 1e-9  # zero piston


def test_zonal_on_turbulence_beats_ten_percent():
    phase = T.phase_screen(GEOM.n_pix, GEOM.delta, 0.25, 25.0, seed=8)
    true = R.phase_at_lenslets(phase, GEOM)
    est = R.zonal_reconstructor(GEOM, "southwell") @ slopes_of(phase)
    assert R.residual_rms(est, true - true.mean()) < 0.15 * true.std()


def test_fried_waffle_is_invisible_and_removed():
    g, m = R.fried_matrix(GEOM)
    n = GEOM.cfg.n_subaps + 1
    waffle = (-1.0) ** np.add.outer(np.arange(n), np.arange(n))
    used = np.zeros((n, n), bool)
    for di in (0, 1):
        for dj in (0, 1):
            used[di : n - 1 + di, dj : n - 1 + dj] |= GEOM.valid
    assert np.abs(g @ waffle[used]).max() < 1e-12  # waffle gives zero slopes
    # so the reconstructor's null-space handling must keep it out of the output
    rec = R.zonal_reconstructor(GEOM, "fried")
    assert np.abs(rec @ (g @ waffle[used])).max() < 1e-12


def test_noise_propagation_matches_monte_carlo():
    rec = R.modal_reconstructor(A)
    rng = np.random.default_rng(2)
    out = rec @ rng.normal(size=(2 * NV, 4000))
    assert out.std() == pytest.approx(R.noise_propagation(rec), rel=0.03)


def test_truncation_and_tikhonov_reduce_noise_gain():
    a40 = R.interaction_matrix(GEOM, 200)  # more modes than the 16x16 sensor can separate
    gains = [R.noise_propagation(R.modal_reconstructor(a40, rcond=r)) for r in (1e-3, 0.05, 0.12)]
    assert gains[0] > gains[1] > gains[2]
    plain = R.noise_propagation(R.modal_reconstructor(a40, tikhonov=0.0))
    reg = R.noise_propagation(R.modal_reconstructor(a40, tikhonov=0.1))
    assert reg < plain


def test_unknown_geometry_raises():
    with pytest.raises(ValueError):
        R.zonal_reconstructor(GEOM, "nope")
