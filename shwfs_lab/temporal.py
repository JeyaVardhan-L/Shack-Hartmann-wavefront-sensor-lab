"""Temporal turbulence characterisation: wind velocity, coherence time tau0, Greenwood frequency.

Works on slope time series gx, gy [rad/m] of shape (T, n_sub, n_sub) (NaN or any value outside
`valid`), sampled every dt seconds. Frozen flow (Taylor): the slope pattern moves with the wind
velocity v, so the slope at lenslet x at time t + tau equals the slope at x - v tau at time t.
Units: metres, seconds, radians.
"""

from __future__ import annotations

import numpy as np

from shwfs_lab.characterize import slope_difference_model  # noqa: F401  (spatial model)

TAU0_COEFF = 0.314  # tau0 = 0.314 r0 / v   (Fried 1990; Roddier 1981)
GREENWOOD_COEFF = 0.427  # f_G = 0.427 v / r0   (single layer)


# ------------------------------------------------------------------ coherence time, bandwidth


def effective_wind_speed(weights, speeds) -> float:
    """Turbulence-weighted wind speed (sum w_i v_i^(5/3))^(3/5) for layers with weights w_i
    (fractions of the total turbulence strength, summing to 1) and speeds v_i [m/s]."""
    w, v = np.asarray(weights, float), np.asarray(speeds, float)
    return float((w * v ** (5 / 3)).sum() ** 0.6)


def tau0(r0: float, v: float) -> float:
    """Coherence time [s]: the lag at which the phase structure function at one point is 1 rad^2.

    D(tau) = 6.88 (v tau / r0)^(5/3) = 1  ->  tau0 = 0.314 r0 / v.
    """
    return TAU0_COEFF * r0 / v


def greenwood_frequency(r0: float, v: float) -> float:
    """Greenwood frequency [Hz]: f_G = 0.427 v / r0 (single layer; pass the effective speed for
    several layers). A loop with closed-loop bandwidth f_3dB leaves a servo-lag phase error
    variance of about (f_G / f_3dB)^(5/3) rad^2."""
    return GREENWOOD_COEFF * v / r0


# --------------------------------------------------------------------- wind from slopes


def slope_crosscorr(gx, gy, valid, lags, max_off: int = 4):
    """Spatio-temporal cross-correlation of slopes.

    C[k, dy + max_off, dx + max_off] = < g(x, t) g(x + (dx, dy), t + lags[k]) >, averaged over t
    and the lenslet pairs where both are valid, for both slope components (gx with gx, gy with gy).
    Offsets dx, dy are in lenslets (x = column, y = row). The time mean of every lenslet is
    removed first. For frozen flow, C peaks at (dx, dy) = v * lag * dt / d.
    """
    n = valid.shape[0]
    out = np.zeros((len(lags), 2 * max_off + 1, 2 * max_off + 1))
    comps = []
    for g in (gx, gy):
        g = np.where(valid, g, 0.0)
        g = (g - g.mean(axis=0)) * valid
        comps.append(g)
    for k, lag in enumerate(lags):
        for dy in range(-max_off, max_off + 1):
            for dx in range(-max_off, max_off + 1):
                ys, ye = max(0, -dy), min(n, n - dy)
                xs, xe = max(0, -dx), min(n, n - dx)
                pair = valid[ys:ye, xs:xe] & valid[ys + dy : ye + dy, xs + dx : xe + dx]
                if not pair.any():
                    continue
                tot = 0.0
                for g in comps:
                    a = g[: len(g) - lag, ys:ye, xs:xe]
                    b = g[lag:, ys + dy : ye + dy, xs + dx : xe + dx]
                    tot += np.mean((a * b)[:, pair])
                out[k, dy + max_off, dx + max_off] = tot / 2
    return out


def _peak(c: np.ndarray, max_off: int) -> tuple[float, float]:
    """Sub-lenslet peak (dx, dy) of a 2D correlation by parabolas through the maximum."""
    iy, ix = np.unravel_index(c.argmax(), c.shape)

    def refine(m, i):
        if i == 0 or i == len(m) - 1:
            return float(i)
        den = m[i - 1] - 2 * m[i] + m[i + 1]
        return i + (0.5 * (m[i - 1] - m[i + 1]) / den if den != 0 else 0.0)

    return refine(c[iy, :], ix) - max_off, refine(c[:, ix], iy) - max_off


def wind_from_slopes(gx, gy, valid, dt: float, d: float, max_off: int = 4):
    """Wind speed [m/s] and direction [rad, 0 = +x (columns), pi/2 = +y (rows)] from slopes.

    The correlation peak displacement grows as v * lag * dt / d. Peaks are found for several lags
    and a line through the origin is fitted:  displacement = (v dt / d) * lag.
    Lags are chosen so the expected shift is 0.5 to 2.5 lenslets (a first pass with lags 1-3
    estimates the speed). Returns (speed, direction).
    """

    def fit(lags):
        corr = slope_crosscorr(gx, gy, valid, lags, max_off)
        pk = np.array([_peak(c, max_off) for c in corr])  # (K, 2) displacement in lenslets
        lag = np.array(lags, float)[:, None]
        vel = (lag * pk).sum(axis=0) / (lag**2).sum() * d / dt  # least squares through 0
        return vel

    vel = fit([1, 2, 3])
    shift_per_lag = max(np.hypot(*vel) * dt / d, 1e-3)  # lenslets per frame
    lags = [k for k in range(1, 40) if 0.5 <= k * shift_per_lag <= 2.5][:8]
    if lags:
        vel = fit(lags)
    return float(np.hypot(*vel)), float(np.arctan2(vel[1], vel[0]))


# ------------------------------------------------------- tau0 from the temporal structure function


def temporal_slope_structure(gx, gy, valid, lags, noise_var: float = 0.0) -> np.ndarray:
    """D_g(tau) = < (g(x, t + tau) - g(x, t))^2 >  [(rad/m)^2] over lenslets, time and both
    components, minus 2 * noise_var (white slope noise)."""
    out = []
    for lag in lags:
        tot = 0.0
        for g in (gx, gy):
            diff = (g[lag:] - g[:-lag])[:, valid]
            tot += np.mean(diff**2)
        out.append(tot / 2 - 2 * noise_var)
    return np.array(out)


def slope_temporal_model(taus, speed, wind_dir, d, L0=np.inf) -> np.ndarray:
    """Theory of D_g(tau) for r0 = 1 m (multiply by r0^(-5/3)): a lenslet's slope compared with
    the slope a distance v tau away along the wind, averaged over gx and gy.

    Same Fourier integral as `slope_difference_model` but with an arbitrary separation vector.
    """
    f = np.concatenate([np.geomspace(1e-3, 1.0, 300), np.arange(1.0, 8.0 / d, 0.05)[1:]])
    th = (np.arange(96) + 0.5) * 2 * np.pi / 96
    ff, tt = np.meshgrid(f, th, indexing="ij")
    fx, fy = ff * np.cos(tt), ff * np.sin(tt)
    inv_l2 = 0.0 if np.isinf(L0) else 1.0 / L0**2
    psd = 0.0229 * (ff**2 + inv_l2) ** (-11 / 6)
    sinc2 = np.sinc(fx * d) ** 2 * np.sinc(fy * d) ** 2
    weight = psd * 0.5 * ((2 * np.pi * fx) ** 2 + (2 * np.pi * fy) ** 2) * sinc2
    out = []
    for tau in np.atleast_1d(taus):
        s = speed * tau
        phase = 2 * np.pi * (fx * s * np.cos(wind_dir) + fy * s * np.sin(wind_dir))
        integrand = weight * (1 - np.cos(phase)) * ff
        out.append(2 * np.sum(np.trapezoid(integrand, f, axis=0)) * (2 * np.pi / 96))
    return np.array(out)


def speed_from_temporal_slopes(
    gx, gy, valid, dt: float, d: float, r0: float, L0: float, wind_dir: float,
    lags=(1, 2, 3, 4, 6, 8), noise_var: float = 0.0,
) -> float:
    """Wind speed [m/s] from the temporal slope structure function, given r0, L0 and the wind
    direction: the v that best matches D_g(tau) to r0^(-5/3) * slope_temporal_model(tau, v)."""
    meas = temporal_slope_structure(gx, gy, valid, lags, noise_var)
    taus = np.array(lags) * dt
    speeds = np.geomspace(0.5, 80.0, 40)
    err = [np.sum(np.log(meas / (r0 ** (-5 / 3) * slope_temporal_model(taus, v, wind_dir, d, L0)))
                  ** 2) for v in speeds]
    i = int(np.argmin(err))
    lo, hi = speeds[max(i - 1, 0)], speeds[min(i + 1, len(speeds) - 1)]
    fine = np.linspace(lo, hi, 15)
    err = [np.sum(np.log(meas / (r0 ** (-5 / 3) * slope_temporal_model(taus, v, wind_dir, d, L0)))
                  ** 2) for v in fine]
    return float(fine[int(np.argmin(err))])
