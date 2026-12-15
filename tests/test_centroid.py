import numpy as np
import pytest

from shwfs_lab import centroid as C
from shwfs_lab import wfs
from shwfs_lab.config import SystemConfig

CFG = SystemConfig(photons_per_subap=1000.0)
GEOM = wfs.make_geometry(CFG)
TRUE = np.array([-1.3, -0.75, -0.5, -0.25, 0.0, 0.1, 0.33, 0.5, 0.8, 1.2])
IMGS = wfs.spots_from_shifts(TRUE, -0.5 * TRUE, GEOM)  # y shifts are half the x shifts


def test_correlation_recovers_known_subpixel_shifts():
    x, y = C.correlation(IMGS, C.make_template(GEOM))
    assert np.abs(x - 8 - TRUE).max() < 0.01
    assert np.abs(y - 8 + 0.5 * TRUE).max() < 0.01


def test_weighted_cog_recovers_shifts_within_window():
    x, _ = C.weighted_cog(IMGS, sigma=2.0, n_iter=8)
    small = np.abs(TRUE) <= 0.5
    assert np.abs(x - 8 - TRUE)[small].max() < 0.03


def test_cog_methods_have_a_gain_error_that_calibration_mostly_fixes():
    shifts = np.array([-0.4, -0.2, 0.2, 0.4])
    imgs = wfs.spots_from_shifts(shifts, np.zeros(4), GEOM)
    for method, kw in (("cog", {}), ("thresholded_cog", {"frac": 0.1})):
        x, _ = C.centroids(imgs, method, **kw)
        gain = C.optical_gain(GEOM, method, **kw)
        assert gain != pytest.approx(1.0, abs=0.02), (method, gain)  # never exactly 1
        raw_err = np.abs(x - 8 - shifts).max()
        cal_err = np.abs((x - 8) / gain - shifts).max()
        # The even-sized window is not symmetric about the spot (8 px left, 7 right) and
        # the sinc^2 tails wrap round, so CoG is asymmetric in sign: a gain cannot fully fix it.
        assert cal_err < 0.05 and cal_err < raw_err


def test_correlation_and_weighted_gain_close_to_one():
    t = C.make_template(GEOM)
    assert C.optical_gain(GEOM, "correlation", template=t) == pytest.approx(1.0, abs=0.01)
    assert C.optical_gain(GEOM, "weighted_cog", sigma=2.0, n_iter=8) == pytest.approx(1.0, abs=0.05)


def test_flat_wavefront_all_methods_at_centre():
    flat = wfs.spots_from_shifts(np.zeros(3), np.zeros(3), GEOM)
    t = C.make_template(GEOM)
    for method, kw in (("cog", {}), ("thresholded_cog", {}), ("weighted_cog", {}),
                       ("correlation", {"template": t})):
        x, y = C.centroids(flat, method, **kw)
        assert np.allclose([x, y], 8.0, atol=1e-6), method


def test_reference_centroids_and_shifts_full_frame():
    ref = C.reference_centroids(GEOM, "cog")
    flat = wfs.spot_images(np.zeros((GEOM.n_pix, GEOM.n_pix)), GEOM)
    sx, sy = C.shifts(flat, ref, "cog")
    assert np.abs(sx).max() < 1e-9 and np.abs(sy).max() < 1e-9


def test_threshold_removes_background_bias():
    rng = np.random.default_rng(0)
    imgs = wfs.spots_from_shifts(np.full(200, 0.4), np.zeros(200), GEOM, flux=300.0)
    noisy = rng.poisson(imgs + 3.0).astype(float)  # background of 3 e-/pixel
    plain, _ = C.cog(noisy)
    thr, _ = C.thresholded_cog(noisy, threshold=4.0)
    assert abs(thr.mean() - 8 - 0.4 * C.optical_gain(GEOM, "thresholded_cog", frac=0.1)) < abs(
        plain.mean() - 8 - 0.4
    )


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        C.centroids(IMGS, "nope")


def test_batch_shapes():
    imgs = wfs.spot_images(np.zeros((GEOM.n_pix, GEOM.n_pix)), GEOM)
    x, y = C.centroids(imgs, "weighted_cog")
    assert x.shape == (16, 16) and y.shape == (16, 16)
    x, _ = C.correlation(imgs[:2], C.make_template(GEOM))
    assert x.shape == (2, 16)
