import numpy as np
import pytest

from shwfs_lab import turbulence as T
from shwfs_lab import wfs
from shwfs_lab.config import SystemConfig

CFG = SystemConfig(n_subaps=16, pix_per_subap=16, oversample=2, photons_per_subap=1000.0)
GEOM = wfs.make_geometry(CFG)


def cog(images):
    """Plain centre of gravity (x, y) in pixels for every lenslet; test helper only."""
    w = images.shape[-1]
    idx = np.arange(w)
    tot = images.sum(axis=(-2, -1))
    x = (images.sum(axis=-2) * idx).sum(-1) / np.where(tot > 0, tot, 1)
    y = (images.sum(axis=-1) * idx).sum(-1) / np.where(tot > 0, tot, 1)
    return x, y


def tilt_phase(shift_px, axis):
    """Phase screen whose lenslet spots shift by `shift_px` along `axis` (0 = x, 1 = y)."""
    g = shift_px / GEOM.gradient_to_shift  # rad/m
    c = (np.arange(GEOM.n_pix) - (GEOM.n_pix - 1) / 2) * GEOM.delta
    x, y = np.meshgrid(c, c)
    return g * (x if axis == 0 else y)


def test_geometry():
    assert GEOM.n_pix == 128 and GEOM.npx == 8 and GEOM.window == 16
    assert 190 <= GEOM.n_valid <= 212  # about pi/4 * 256 = 201
    assert not GEOM.valid[0, 0] and GEOM.valid[8, 8]
    assert GEOM.fraction[8, 8] == 1.0


FULL = GEOM.valid & (GEOM.fraction == 1.0)  # lenslets completely inside the pupil


def test_flat_wavefront_spots_at_reference():
    img = wfs.spot_images(np.zeros((GEOM.n_pix, GEOM.n_pix)), GEOM)
    x, y = cog(img)
    # Fully lit lenslets are symmetric, so the spot is exactly at the reference. (Edge lenslets cut
    # by the round pupil have lopsided spots, a real effect, so they are excluded here.)
    assert np.allclose(x[FULL], 8.0, atol=1e-9) and np.allclose(y[FULL], 8.0, atol=1e-9)
    assert np.unravel_index(img[8, 8].argmax(), img[8, 8].shape) == (8, 8)


def peak_position(patch_field, n_win, step=0.01):
    """Sub-pixel (u, v) position of the intensity peak of one lenslet, by direct DFT on a fine
    grid (no centroiding bias). Independent check of the phase-to-shift relation."""
    n = np.arange(patch_field.shape[0])
    grid = np.arange(n_win / 2 - 1.5, n_win / 2 + 1.5, step)
    ph = np.exp(-2j * np.pi * np.outer(grid - n_win / 2, n) / n_win)  # (grid, n)
    inten = np.abs(ph @ patch_field @ ph.T) ** 2  # rows = v (y), cols = u (x)
    iv, iu = np.unravel_index(inten.argmax(), inten.shape)
    return grid[iu], grid[iv]


def test_flux_normalisation():
    img = wfs.spot_images(np.zeros((GEOM.n_pix, GEOM.n_pix)), GEOM)
    assert img[8, 8].sum() == pytest.approx(1000.0)
    edge = np.argwhere(GEOM.valid & (GEOM.fraction < 1))[0]
    assert img[tuple(edge)].sum() == pytest.approx(1000.0 * GEOM.fraction[tuple(edge)])


def test_integer_pixel_tilt_is_exact_circular_shift():
    ref = wfs.spot_images(np.zeros((GEOM.n_pix, GEOM.n_pix)), GEOM)
    tilted = wfs.spot_images(tilt_phase(2.0, axis=0), GEOM)
    assert np.allclose(tilted, np.roll(ref, 2, axis=-1), atol=1e-9)  # +x tilt moves spot +x
    tilted_y = wfs.spot_images(tilt_phase(-3.0, axis=1), GEOM)
    assert np.allclose(tilted_y, np.roll(ref, -3, axis=-2), atol=1e-9)


@pytest.mark.parametrize("axis", [0, 1])
def test_pure_tip_tilt_gives_uniform_expected_shift(axis):
    shift = 0.63
    phase = tilt_phase(shift, axis)
    field = GEOM.mask * np.exp(1j * phase)
    pos = []
    for i, j in np.argwhere(FULL)[::7]:  # a sample of lenslets across the pupil
        patch = field[i * 8 : (i + 1) * 8, j * 8 : (j + 1) * 8]
        pos.append(peak_position(patch, GEOM.window))
    pos = np.array(pos) - 8.0
    assert np.allclose(pos[:, axis], shift, atol=0.011)  # same expected shift everywhere
    assert np.allclose(pos[:, 1 - axis], 0.0, atol=0.011)
    # The centre-of-gravity of the same spots is uniform too, but biased low by the window cut.
    got = cog(wfs.spot_images(phase, GEOM))[axis][FULL] - 8.0
    assert got.std() < 1e-6 and 0.8 * shift < got.mean() < shift


def test_centroid_shift_matches_true_gradient_for_turbulence():
    phase = T.phase_screen(GEOM.n_pix, GEOM.delta, 0.4, 25.0, seed=3)  # weak turbulence
    gx, gy = wfs.mean_gradient(phase, GEOM)
    x, y = cog(wfs.spot_images(phase, GEOM))
    v = GEOM.valid & (GEOM.fraction == 1)
    meas = np.concatenate([(x - 8)[v], (y - 8)[v]])
    true = np.concatenate([gx[v], gy[v]]) * GEOM.gradient_to_shift
    slope = (meas @ true) / (true @ true)
    assert slope == pytest.approx(1.0, abs=0.08)
    assert np.corrcoef(meas, true)[0, 1] > 0.98


def test_noise_statistics():
    rng = np.random.default_rng(0)
    cfg = CFG.with_(photons_per_subap=200.0, read_noise=3.0, background=2.0)
    geom = wfs.make_geometry(cfg)
    img = wfs.spot_images(np.zeros((geom.n_pix, geom.n_pix)), geom)
    noisy = np.array([wfs.add_noise(img, cfg, rng) for _ in range(300)])
    sub = (8, 8)
    mean_total = noisy[:, sub[0], sub[1]].sum(axis=(-2, -1)).mean()
    assert mean_total == pytest.approx(200.0 + 2.0 * 256, rel=0.02)
    # a dark corner pixel: Poisson(2) + N(0, 3): variance 2 + 9
    corner = noisy[:, 8, 8, 0, 0]
    assert corner.mean() == pytest.approx(2.0, abs=0.5)
    assert corner.var() == pytest.approx(11.0, rel=0.25)


def test_detector_frame_layout():
    img = np.arange(16 * 16 * 4 * 4, dtype=float).reshape(16, 16, 4, 4)
    frame = wfs.detector_frame(img)
    assert frame.shape == (64, 64)
    assert np.array_equal(frame[4:8, 8:12], img[1, 2])


def test_simulate_frames_shapes_and_reproducible():
    cfg = CFG.with_(n_subaps=6, pix_per_subap=8, oversample=2, wind_speed=20.0)
    g = wfs.make_geometry(cfg)
    a = list(wfs.simulate_frames(g, 3))
    b = list(wfs.simulate_frames(g, 3))
    assert a[0][0].shape == (24, 24) and a[0][1].shape == (6, 6, 8, 8)
    assert np.array_equal(a[2][1], b[2][1])
