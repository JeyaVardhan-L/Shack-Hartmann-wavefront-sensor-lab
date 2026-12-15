"""Spot centroiding: four ways to turn a lenslet image into a sub-pixel (x, y) position.

All functions take images of shape (..., N, N) [photons or counts] and return (x, y), each of
shape (...), in detector pixel index units (column = x, row = y). A diffraction-limited spot
at the reference is at (N/2, N/2).

1. `cog`               centre of gravity:             x = sum(x I) / sum(I)
2. `thresholded_cog`   subtract a threshold T, clip at 0, then CoG
3. `weighted_cog`      CoG of I * w, w a Gaussian centred on the spot (iterated)
4. `correlation`       cross-correlate with a template spot, find the peak to sub-pixel accuracy

Shifts relative to a reference are measured with the SAME method (`shifts`), which removes the
method's constant bias for each lenslet. The gain (pixels per true pixel) is not removed: see
`optical_gain`.
"""

from __future__ import annotations

import numpy as np

from shwfs_lab.wfs import WFSGeometry, spot_images, spots_from_shifts


def _cog_xy(images: np.ndarray, weights: np.ndarray | None = None):
    n = images.shape[-1]
    idx = np.arange(n, dtype=float)
    img = images if weights is None else images * weights
    tot = img.sum(axis=(-2, -1))
    safe = np.where(np.abs(tot) > 1e-12, tot, 1.0)
    x = (img.sum(axis=-2) * idx).sum(axis=-1) / safe
    y = (img.sum(axis=-1) * idx).sum(axis=-1) / safe
    bad = np.abs(tot) <= 1e-12
    return np.where(bad, n / 2, x), np.where(bad, n / 2, y)


def cog(images: np.ndarray, background: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Centre of gravity after subtracting a known constant `background` per pixel."""
    return _cog_xy(images - background)


def thresholded_cog(
    images: np.ndarray, frac: float = 0.1, threshold: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """CoG of max(I - T, 0). T = `threshold` [counts] if given, else frac * max(I) per image."""
    t = threshold if threshold is not None else frac * images.max(axis=(-2, -1), keepdims=True)
    return _cog_xy(np.clip(images - t, 0.0, None))


def weighted_cog(
    images: np.ndarray, sigma: float = 1.5, n_iter: int = 4, background: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted CoG: sum(x w I) / sum(w I) with w = Gaussian (std `sigma` px) centred on the
    current estimate, starting at the window centre and iterated `n_iter` times.

    The weight suppresses the noisy far wings. A fixed centre would pull the estimate towards
    the centre (gain < 1); re-centring on the estimate removes most of that.
    """
    img = images - background
    n = img.shape[-1]
    idx = np.arange(n, dtype=float)
    x = np.full(img.shape[:-2], n / 2)
    y = np.full(img.shape[:-2], n / 2)
    for _ in range(n_iter):
        wx = np.exp(-0.5 * ((idx - x[..., None]) / sigma) ** 2)
        wy = np.exp(-0.5 * ((idx - y[..., None]) / sigma) ** 2)
        x, y = _cog_xy(img, wy[..., :, None] * wx[..., None, :])
    return x, y


def make_template(geom: WFSGeometry) -> np.ndarray:
    """Template spot for correlation: the noiseless spot of a fully lit lenslet at the reference."""
    return spots_from_shifts(np.zeros(1), np.zeros(1), geom, flux=1.0)[0]


def correlation(
    images: np.ndarray, template: np.ndarray, max_shift: float = 2.5, step: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """Correlation centroiding. Position = N/2 + (shift that best matches the template).

    The circular cross-correlation C(s) = sum_k conj(T_k) I_k exp(2 pi i k . s / N) is computed
    with FFTs. Its integer-pixel peak is found first, then C is evaluated directly (matrix DFT)
    on a fine grid of fractional shifts (spacing `step` px) around it, and refined with a
    parabola. Works for |shift| < max_shift pixels.
    """
    n = images.shape[-1]
    lead = images.shape[:-2]
    flat = images.reshape(-1, n, n)
    cross = np.fft.fft2(flat) * np.conj(np.fft.fft2(template))
    coarse = np.fft.ifft2(cross).real  # lag s at index s mod N
    k = np.fft.fftfreq(n, d=1.0 / n)  # integer frequencies, matching fft2 ordering
    out_x, out_y = np.empty(len(flat)), np.empty(len(flat))
    offs = np.arange(-1.0, 1.0 + step / 2, step)
    lags = np.fft.fftfreq(n, d=1.0 / n)
    window = np.abs(lags) <= max_shift
    masked = np.where(window[:, None] & window[None, :], coarse, -np.inf)
    iy, ix = np.unravel_index(masked.reshape(len(flat), -1).argmax(axis=1), (n, n))
    cy, cx = lags[iy], lags[ix]
    for m in range(len(flat)):
        ex = np.exp(2j * np.pi * k[None, :] * (cx[m] + offs)[:, None] / n)  # (G, N) over kx
        ey = np.exp(2j * np.pi * k[None, :] * (cy[m] + offs)[:, None] / n)  # (G, N) over ky
        fine = (ey @ cross[m] @ ex.T).real  # (G_y, G_x)
        gy, gx = np.unravel_index(fine.argmax(), fine.shape)
        out_x[m] = cx[m] + offs[gx] + _parabola(fine[gy, max(gx - 1, 0) : gx + 2], gx, step)
        out_y[m] = cy[m] + offs[gy] + _parabola(fine[max(gy - 1, 0) : gy + 2, gx], gy, step)
    return (out_x + n / 2).reshape(lead), (out_y + n / 2).reshape(lead)


def _parabola(three: np.ndarray, i: int, step: float) -> float:
    """Sub-grid offset of a parabola's peak through 3 samples (0 at the edges)."""
    if len(three) < 3 or i == 0:
        return 0.0
    a, b, c = three
    denom = a - 2 * b + c
    return 0.0 if denom == 0 else 0.5 * (a - c) / denom * step


METHODS = ("cog", "thresholded_cog", "weighted_cog", "correlation")


def centroids(images: np.ndarray, method: str = "cog", **kw) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch by method name. `correlation` needs template=...; others take their kwargs."""
    if method == "correlation":
        return correlation(images, **kw)
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}, choose from {METHODS}")
    return globals()[method](images, **kw)


def reference_centroids(geom: WFSGeometry, method: str = "cog", **kw):
    """Centroid of every lenslet for a flat wavefront (noiseless) with the same method.

    Edge lenslets cut by the pupil have lopsided spots, so their reference is not N/2.
    """
    flat = spot_images(np.zeros((geom.n_pix, geom.n_pix)), geom)
    return centroids(flat, method, **kw)


def shifts(images: np.ndarray, ref: tuple[np.ndarray, np.ndarray], method: str = "cog", **kw):
    """Spot shifts (sx, sy) [px] = centroid(images) - reference, per lenslet."""
    x, y = centroids(images, method, **kw)
    return x - ref[0], y - ref[1]


def optical_gain(
    geom: WFSGeometry, method: str = "cog", test_shift: float = 0.3, **kw
) -> float:
    """Measured pixels per true pixel for a small shift on a fully lit lenslet (1 = perfect).

    A centroider that is biased low (CoG) has gain < 1. Divide measured shifts by this gain
    to get calibrated slopes.
    """
    s = np.array([test_shift, -test_shift])
    z = np.zeros(2)
    x, _ = centroids(spots_from_shifts(s, z, geom, flux=1000.0), method, **kw)
    return float((x[0] - x[1]) / (2 * test_shift))
