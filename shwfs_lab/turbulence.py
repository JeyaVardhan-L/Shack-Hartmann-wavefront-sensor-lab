"""Atmospheric phase screens (Kolmogorov / von Karman), FFT method with subharmonics.

Units: lengths in metres, spatial frequency f in cycles/m, phase in radians.
Everything here follows the standard recipe (Lane et al. 1992, Johansson & Gavel 1994,
Schmidt 2010, "Numerical Simulation of Optical Wave Propagation"), written out from scratch.
"""

from __future__ import annotations

import numpy as np
from scipy.special import j0

# Phase PSD constant, f in cycles/m. 0.0229 (not the rounded 0.023) gives D = 6.88 (r/r0)^(5/3).
PSD_CONST = 0.0229
_K0 = 3  # the (2*_K0+1)^2 FFT cells around f = 0 are handled by the low-frequency part
_PAD = 12  # pixels of margin around the window for the spline prefilter
_NSUB = 16  # sub-samples per axis when averaging the PSD over a cell


def phase_psd(f: np.ndarray, r0: float, L0: float = np.inf) -> np.ndarray:
    """Von Karman phase power spectral density [rad^2 m^2].

    Phi(f) = 0.0229 r0^(-5/3) (f^2 + 1/L0^2)^(-11/6),   f in cycles/m  (Kolmogorov if L0 = inf).
    The f = 0 value is returned as 0 for Kolmogorov (piston is undefined).
    """
    f = np.asarray(f, dtype=float)
    f2 = f**2 + (0.0 if np.isinf(L0) else 1.0 / L0**2)
    with np.errstate(divide="ignore"):
        psd = PSD_CONST * r0 ** (-5.0 / 3.0) * f2 ** (-11.0 / 6.0)
    psd = np.where(np.isfinite(psd), psd, 0.0)
    return psd


def _fft_part(
    rng: np.random.Generator, n: int, delta: float, r0: float, L0: float
) -> np.ndarray:
    """High-frequency part: random Fourier coefficients weighted by sqrt(PSD), one inverse FFT.

    phi(x) = Re sum_k c_k exp(2 pi i f_k x),  c_k ~ CN(0,1) * sqrt(Phi(f_k)) * df.
    The block of cells around f = 0 is left out: `_low_frequency_part` covers it.
    """
    df = 1.0 / (n * delta)
    fx = np.fft.fftfreq(n, d=delta)  # cycles/m, unshifted order
    fxx, fyy = np.meshgrid(fx, fx)
    amp = np.sqrt(phase_psd(np.hypot(fxx, fyy), r0, L0)) * df
    for ix in range(-_K0, _K0 + 1):
        for iy in range(-_K0, _K0 + 1):
            amp[iy % n, ix % n] = 0.0
    c = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * amp
    # ifft2 divides by n^2; multiply back so it is a plain sum over k.
    return (np.fft.ifft2(c) * n * n).real


def _low_frequency_part(
    rng: np.random.Generator, n: int, delta: float, r0: float, L0: float, levels: int = 10
) -> np.ndarray:
    """Power below the FFT grid: the cells around f = 0, which the FFT grid cannot resolve.

    Level 0 holds the cells of width df = 1/(n delta) within _K0 cells of the origin.
    Level p >= 1 splits the empty centre again into 3x3 cells of width df / 3^p
    (Lane et al. 1992 "subharmonics").
    Each cell gets ONE sinusoid whose variance is the PSD integrated over the cell. The PSD is
    very steep near f = 0, so the sinusoid's frequency is drawn at random inside the cell,
    with probability proportional to the PSD. That keeps D(r) unbiased at every separation.
    Kolmogorov D(r) gets a share ~ f_min^(1/3) from below f_min, so many levels (10) are used.
    Returns the phase with its spatial mean removed.
    """
    x = (np.arange(n) - n / 2) * delta
    out = np.zeros((n, n))
    sub = (np.arange(_NSUB) + 0.5) / _NSUB - 0.5  # sub-cell centres, in cell widths
    for p in range(levels + 1):
        w = 1.0 / (n * delta * 3**p)  # cell width at this level
        k_max = _K0 if p == 0 else 1
        for ix in range(-k_max, k_max + 1):
            for iy in range(-k_max, k_max + 1):
                if ix == 0 and iy == 0:
                    continue
                gx, gy = np.meshgrid((ix + sub) * w, (iy + sub) * w)
                psd = phase_psd(np.hypot(gx, gy), r0, L0).ravel()
                var = psd.sum() * (w / _NSUB) ** 2  # integral of PSD over the cell
                k = rng.choice(psd.size, p=psd / psd.sum())
                fx = gx.ravel()[k] + (rng.random() - 0.5) * w / _NSUB
                fy = gy.ravel()[k] + (rng.random() - 0.5) * w / _NSUB
                c = (rng.standard_normal() + 1j * rng.standard_normal()) * np.sqrt(var)
                # exp(2 pi i (fx x + fy y)) is separable, so use an outer product (rows = y)
                out += (c * np.outer(np.exp(2j * np.pi * fy * x), np.exp(2j * np.pi * fx * x))).real
    return out - out.mean()


def phase_screen(
    n: int,
    delta: float,
    r0: float,
    L0: float = np.inf,
    seed: int | np.random.Generator | None = None,
    subharmonics: bool = True,
) -> np.ndarray:
    """One n x n turbulent phase screen [rad] with pixel size `delta` [m].

    The screen is a sample of a Gaussian random field with von Karman statistics.
    Without subharmonics the FFT method has no power below f = 1/(n delta), so large-scale
    tilt is too weak; subharmonics add it back.
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    screen = _fft_part(rng, n, delta, r0, L0)
    if subharmonics:
        screen = screen + _low_frequency_part(rng, n, delta, r0, L0)
    return screen


def structure_function_theory(r: np.ndarray, r0: float, L0: float = np.inf) -> np.ndarray:
    """Phase structure function D(r) [rad^2].

    Kolmogorov: D(r) = 6.88 (r / r0)^(5/3).
    von Karman: D(r) = 2 int Phi(f) [1 - J0(2 pi f r)] 2 pi f df, integrated numerically.
    """
    r = np.atleast_1d(np.asarray(r, dtype=float))
    if np.isinf(L0):
        return 6.88 * (r / r0) ** (5.0 / 3.0)

    def one(rr: float) -> float:
        # Integrate in log f on a dense grid (the J0 oscillation needs many points per decade).
        lo, hi = np.log(1e-6 / L0), np.log(1e4 / rr)
        f = np.exp(np.linspace(lo, hi, 60000))
        integrand = phase_psd(f, r0, L0) * (1.0 - j0(2 * np.pi * f * rr)) * 2 * np.pi * f * f
        return 2.0 * np.trapezoid(integrand, np.log(f))

    return np.array([one(rr) for rr in r])


def structure_function(screens: np.ndarray, seps_pix: np.ndarray) -> np.ndarray:
    """Empirical D(r) = <(phi(x+r) - phi(x))^2> along x and y, in pixel separations [rad^2].

    `screens` has shape (n_screens, n, n). Average over all positions, both axes, all screens.
    """
    screens = np.asarray(screens)
    if screens.ndim == 2:
        screens = screens[None]
    out = []
    for s in seps_pix:
        s = int(s)
        dx = screens[:, :, s:] - screens[:, :, :-s]
        dy = screens[:, s:, :] - screens[:, :-s, :]
        out.append(0.5 * (np.mean(dx**2) + np.mean(dy**2)))
    return np.array(out)


def aperture_phase_variance(screens: np.ndarray, mask: np.ndarray) -> float:
    """Piston-removed phase variance inside a boolean aperture mask, averaged over screens [rad^2].

    Theory (Noll 1976, Kolmogorov): sigma^2 = 1.0299 (D / r0)^(5/3).
    """
    screens = np.asarray(screens)
    vals = screens[:, mask]
    vals = vals - vals.mean(axis=1, keepdims=True)
    return float(np.mean(vals**2))


def r0_at_wavelength(r0_ref: float, wl_ref: float, wl: float) -> float:
    """Scale Fried parameter between wavelengths: r0 proportional to lambda^(6/5)."""
    return r0_ref * (wl / wl_ref) ** 1.2


# ---------------------------------------------------------------------------------------------
# Frozen-flow time series
# ---------------------------------------------------------------------------------------------

# (fraction of turbulence strength, wind speed [m/s], wind direction [rad])
Layer = tuple[float, float, float]


def _next_pow2(m: int) -> int:
    return 1 << int(np.ceil(np.log2(m)))


def frozen_flow_series(
    n_pix: int,
    delta: float,
    n_frames: int,
    dt: float,
    r0: float,
    L0: float = np.inf,
    layers: list[Layer] | None = None,
    wind_speed: float = 10.0,
    wind_dir: float = 0.0,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Phase over an n_pix x n_pix pupil grid for n_frames frames [rad], shape (n_frames, n, n).

    Taylor's frozen-flow hypothesis: the turbulence pattern does not change, it is blown past the
    pupil with the wind velocity v. So  phi(x, t) = phi0(x - v t).  Hence the temporal structure
    function at lag tau equals the spatial one at separation v tau.

    Each layer is (weight w, speed [m/s], direction [rad]). Weights sum to 1 and give the share
    of total turbulence strength (Cn^2 integral); a layer has Fried parameter r0 * w^(-3/5).
    With `layers=None` one layer is used with `wind_speed` and `wind_dir`.
    Sub-pixel shifts use cubic-spline interpolation (scipy.ndimage.map_coordinates, order 3).
    """
    from scipy.ndimage import map_coordinates

    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    if layers is None:
        layers = [(1.0, wind_speed, wind_dir)]
    total = sum(w for w, _, _ in layers)
    if not np.isclose(total, 1.0):
        raise ValueError(f"layer weights must sum to 1, got {total}")
    t_total = (n_frames - 1) * dt
    out = np.zeros((n_frames, n_pix, n_pix))
    iy, ix = np.mgrid[:n_pix, :n_pix].astype(float)
    for w, speed, wdir in layers:
        shift_pix = speed * t_total / delta
        n_big = _next_pow2(int(np.ceil(n_pix + shift_pix)) + 2 * _PAD + 8)
        big = phase_screen(n_big, delta, r0 * w ** (-3.0 / 5.0), L0, rng)
        vx, vy = speed * np.cos(wdir) / delta, speed * np.sin(wdir) / delta  # pixels / s
        # Start at the far side so the pattern slides through the middle of the big screen.
        x0 = (n_big - n_pix) / 2 + vx * t_total / 2
        y0 = (n_big - n_pix) / 2 + vy * t_total / 2
        for k in range(n_frames):
            # Pupil pixel (x, y) at time t sees the screen at (x - v t): features move along +v.
            sx, sy = x0 + ix - vx * k * dt, y0 + iy - vy * k * dt
            c0x, c0y = int(np.floor(sx.min())) - _PAD, int(np.floor(sy.min())) - _PAD
            c1y, c1x = int(np.ceil(sy.max())) + _PAD + 1, int(np.ceil(sx.max())) + _PAD + 1
            crop = big[c0y:c1y, c0x:c1x]
            out[k] += map_coordinates(crop, [sy - c0y, sx - c0x], order=3, mode="nearest")
    return out
