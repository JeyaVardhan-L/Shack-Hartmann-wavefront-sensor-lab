"""Turbulence characterisation from SH-WFS data: r0, seeing, outer scale L0.

(tau0, Greenwood frequency and wind estimators live in `temporal.py`.)

Inputs are slope time series gx, gy [rad/m of phase at the sensing wavelength] of shape
(T, n_sub, n_sub), with NaN (or ignored) outside `valid`, or Zernike coefficients [rad].
Units: metres, radians, seconds.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from shwfs_lab.zernike import zernike_variance_vk

ARCSEC = 180 / np.pi * 3600
L0_GRID = np.geomspace(1.0, 500.0, 40)  # candidate outer scales [m]
SLOPE_L0_GRID = np.geomspace(2.0, 500.0, 16)


# ------------------------------------------------------------------------------- seeing


def seeing_fwhm_arcsec(r0: float, wavelength: float, L0: float = np.inf) -> float:
    """Long-exposure seeing FWHM [arcsec]:  0.98 lambda / r0, times the von Karman reduction
    sqrt(1 - 2.183 (r0 / L0)^0.356) (Tokovinin 2002) when L0 is finite."""
    fwhm = 0.98 * wavelength / r0 * ARCSEC
    if np.isfinite(L0):
        fwhm *= np.sqrt(1.0 - 2.183 * (r0 / L0) ** 0.356)
    return float(fwhm)


# ------------------------------------------------------------------ r0 from Zernike variance


def r0_from_zernike(
    coeffs: np.ndarray, D: float, first_mode: int = 4, L0: float = np.inf, noise_var: float = 0.0
) -> float:
    """Fried parameter from measured Zernike coefficient variances.

    coeffs [rad]: shape (T, n_modes) for modes j = 2 .. n_modes+1 (piston left out).
    For every mode j >= first_mode, Var(a_j) = c_j (D/r0)^(5/3); we use the ratio of the summed
    measured variance to the summed theory c_j, which weights modes by their size:
        (D/r0)^(5/3) = sum_j (Var_j - noise_var) / sum_j c_j.
    Tip/tilt (j = 2, 3) are skipped by default: they depend most on L0 and on vibration.
    A finite L0 uses the von Karman variances (`zernike_variance_vk`).
    """
    modes = np.arange(first_mode, coeffs.shape[1] + 2)
    var = coeffs.var(axis=0, ddof=0)[modes - 2] - noise_var
    c = np.array([zernike_variance_vk(int(j), 1.0, D / L0 if np.isfinite(L0) else 0.0)
                  for j in modes])
    return float(D / (var.sum() / c.sum()) ** 0.6)


def l0_from_zernike(coeffs: np.ndarray, D: float, r0: float, grid=L0_GRID) -> float:
    """Outer scale L0 [m] from the tip/tilt variance given r0 (matched against von Karman).

    Tilt variance falls as L0 gets small. Returns the L0 on `grid` whose theory tilt variance,
    (D/r0)^(5/3) * var_vk(j=2,3), is closest to the measured mean variance of modes 2 and 3.
    """
    measured = coeffs[:, :2].var(axis=0).mean()
    theory = np.array([(D / r0) ** (5 / 3) * zernike_variance_vk(2, 1.0, D / L) for L in grid])
    return float(grid[np.argmin(np.abs(np.log(theory / measured)))])


# ----------------------------------------------------------------- r0 from slope variance


def _pair_diff_var(g: np.ndarray, valid: np.ndarray, m: int, axis: int) -> float:
    """Mean squared difference of slopes of lenslet pairs m apart along `axis` (1 = x, 0 = y)."""
    a = np.moveaxis(g, axis + 1, -1)  # (T, ..., along)
    v = np.moveaxis(valid, axis, -1)
    both = v[..., :-m] & v[..., m:]
    diff = (a[..., m:] - a[..., :-m])[:, both]
    return float(np.mean(diff**2))


def differential_slope_variances(gx, gy, valid, seps=(2, 3, 4, 6, 8), noise_var: float = 0.0):
    """Differential slope variances [(rad/m)^2] versus separation m (in lenslet pitches).

    Returns dict with arrays 'long' (gx differenced along x, gy along y, the DIMM longitudinal
    case) and 'trans' (gx along y, gy along x), each averaged over the two components.
    `noise_var` is the variance [(rad/m)^2] of white noise on each slope; the noise adds
    2 * noise_var to every differential variance and is subtracted here.
    """
    lon = [0.5 * (_pair_diff_var(gx, valid, m, 1) + _pair_diff_var(gy, valid, m, 0)) for m in seps]
    tra = [0.5 * (_pair_diff_var(gx, valid, m, 0) + _pair_diff_var(gy, valid, m, 1)) for m in seps]
    return {"seps": np.array(seps), "long": np.array(lon) - 2 * noise_var,
            "trans": np.array(tra) - 2 * noise_var}


def r0_dimm(var: dict, d: float, wavelength: float) -> float:
    """DIMM-style r0 from differential slope variance (Sarazin & Roddier 1990), Kolmogorov.

    Image-motion variance (angle^2) between two apertures of diameter d, separation s:
        longitudinal  sigma^2 = 2 lambda^2 r0^(-5/3) [0.179 d^(-1/3) - 0.0968 s^(-1/3)]
        transverse    sigma^2 = 2 lambda^2 r0^(-5/3) [0.179 d^(-1/3) - 0.145  s^(-1/3)]
    (angle = gradient * lambda / 2 pi). Every (separation, orientation) gives r0; the median is
    returned. It assumes L0 = infinity, so it OVER-estimates r0 when the outer scale is small.
    """
    est = []
    for m, vl, vt in zip(var["seps"], var["long"], var["trans"], strict=True):
        s = m * d
        for v, k in ((vl, 0.0968), (vt, 0.145)):
            ang2 = v * (wavelength / (2 * np.pi)) ** 2
            r0_m53 = 2 * wavelength**2 * (0.179 * d ** (-1 / 3) - k * s ** (-1 / 3)) / ang2
            est.append(r0_m53 ** 0.6)
    return float(np.median(est))


def slope_difference_model(seps_m, d: float, L0: float, kind: str) -> np.ndarray:
    """Cached wrapper, see `_slope_difference_model`."""
    return _slope_difference_model(tuple(np.atleast_1d(seps_m)), d, L0, kind)


@lru_cache(maxsize=512)
def _slope_difference_model(seps_m: tuple, d: float, L0: float, kind: str) -> np.ndarray:
    """Theory of differential slope variance for r0 = 1 m, in (rad/m)^2, von Karman PSD.

    For square lenslets of pitch d the mean gradient has transfer function
    i 2 pi f_x sinc(f_x d) sinc(f_y d), so with s along x ('long') or y ('trans') for gx:
        V(s) = 2 int Phi(f) (2 pi f_x)^2 sinc^2(f_x d) sinc^2(f_y d) (1 - cos(2 pi f.s)) d^2f.
    Multiply by r0^(-5/3) for other r0.
    """
    f = np.concatenate([np.geomspace(1e-3, 1.0, 300), np.arange(1.0, 8.0 / d, 0.05)[1:]])
    th = (np.arange(96) + 0.5) * 2 * np.pi / 96
    ff, tt = np.meshgrid(f, th, indexing="ij")
    fx, fy = ff * np.cos(tt), ff * np.sin(tt)
    inv_l2 = 0.0 if np.isinf(L0) else 1.0 / L0**2
    psd = 0.0229 * (ff**2 + inv_l2) ** (-11 / 6)
    weight = psd * (2 * np.pi * fx) ** 2 * np.sinc(fx * d) ** 2 * np.sinc(fy * d) ** 2
    out = []
    for s in seps_m:
        phase = 2 * np.pi * ((fx if kind == "long" else fy) * s)
        integrand = weight * (1 - np.cos(phase)) * ff  # d^2f = f df dtheta
        # trapezoid over f, plain sum over the periodic angle
        out.append(2 * np.sum(np.trapezoid(integrand, f, axis=0)) * (2 * np.pi / 96))
    return np.array(out)


def r0_l0_from_slopes(
    var: dict, d: float, fit_l0: bool = True, L0_known: float = np.inf, grid=SLOPE_L0_GRID
) -> tuple[float, float]:
    """Fit r0 (and optionally L0) to the differential slope variances with the exact model.

    For each candidate L0 the best r0^(-5/3) is a one-line least squares in relative error;
    the L0 with the smallest misfit wins. Returns (r0 [m], L0 [m]). With fit_l0=False the
    given `L0_known` is used. Only separations >= 2 pitches should be passed in (the default).
    """
    seps_m = var["seps"] * d
    meas = np.concatenate([var["long"], var["trans"]])
    best = (np.inf, np.nan, np.nan)
    for L0 in (grid if fit_l0 else [L0_known]):
        model = np.concatenate([slope_difference_model(seps_m, d, L0, "long"),
                                slope_difference_model(seps_m, d, L0, "trans")])
        ratio = meas / model  # each = r0^(-5/3) if the model were perfect
        k = np.exp(np.mean(np.log(ratio)))
        misfit = float(np.sum(np.log(ratio / k) ** 2))
        if misfit < best[0]:
            best = (misfit, k ** (-0.6), L0)
    return best[1], best[2]


def characterize_static(gx, gy, valid, coeffs, D: float, wavelength: float) -> dict:
    """r0, L0 and seeing from a slope series and its Zernike coefficients.

    1. r0 from the exact differential-slope model, with L0 free (r0 hardly depends on it);
    2. L0 from the tip/tilt variance given that r0;
    3. r0 again with that L0 fixed. Returns r0 [m], L0 [m], seeing [arcsec at `wavelength`].
    L0 needs many independent tilt samples; from a short record treat it as a rough guess.
    """
    d = D / valid.shape[0]
    var = differential_slope_variances(gx, gy, valid)
    r0, _ = r0_l0_from_slopes(var, d)
    L0 = l0_from_zernike(coeffs, D, r0)
    r0, _ = r0_l0_from_slopes(var, d, fit_l0=False, L0_known=L0)
    return {"r0": r0, "L0": L0, "seeing_arcsec": seeing_fwhm_arcsec(r0, wavelength, L0)}
