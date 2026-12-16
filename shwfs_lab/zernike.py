"""Zernike polynomials with Noll (1976) indexing and normalisation, plus Noll turbulence statistics.

Units: the unit disk has radius 1 (rho = r / R, R = D/2). Coefficients are in the same units as
the phase they describe (radians or metres). Covariances are in rad^2 for (D / r0)^(5/3) = 1.

Noll normalisation: (1 / pi) * integral over the unit disk of Z_i Z_j dA = delta_ij, so
the coefficient of mode j is just the mean of (phase * Z_j) over the pupil, and the RMS of the
phase is the root of the summed squared coefficients.
"""

from __future__ import annotations

import numpy as np
from scipy.special import factorial
from scipy.special import gamma as gamma_fn

# Calibrated so that the tilt variance equals the numerical integral of the von Karman/Kolmogorov
# PSD (0.4490 (D/r0)^(5/3), Noll's table says 0.4479). See tests/test_zernike.py.
NOLL_K = 2.2464
PISTON_REMOVED_VARIANCE = 1.0299  # Noll's Delta_1 coefficient (D / r0)^(5/3), rad^2


def noll_to_nm(j: int) -> tuple[int, int]:
    """Noll index j (1, 2, 3, ...) -> radial order n and azimuthal frequency m >= 0.

    Modes are grouped by n (n+1 modes per order). Inside an order the m values go up in pairs.
    Even j are cosine-type, odd j sine-type (see `zernike`).
    """
    if j < 1:
        raise ValueError("Noll index starts at 1")
    n = 0
    while j > (n + 1) * (n + 2) // 2:
        n += 1
    k = j - n * (n + 1) // 2  # position inside the order, 1 .. n+1
    m = 2 * ((k - 1) // 2) + 1 if n % 2 else 2 * (k // 2)
    return n, m


def radial_polynomial(n: int, m: int, rho: np.ndarray) -> np.ndarray:
    """R_n^m(rho) = sum_s (-1)^s (n-s)! / [s! ((n+m)/2 - s)! ((n-m)/2 - s)!] rho^(n-2s)."""
    rho = np.asarray(rho, dtype=float)
    out = np.zeros_like(rho)
    for s in range((n - m) // 2 + 1):
        coef = (-1) ** s * factorial(n - s) / (
            factorial(s) * factorial((n + m) // 2 - s) * factorial((n - m) // 2 - s)
        )
        out = out + coef * rho ** (n - 2 * s)
    return out


def zernike(j: int, rho: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Noll-normalised Zernike mode j at polar coordinates (rho, theta). No masking.

    Z_j = sqrt(n+1) R_n^0                      (m = 0)
    Z_j = sqrt(2(n+1)) R_n^m cos(m theta)      (m != 0, j even)
    Z_j = sqrt(2(n+1)) R_n^m sin(m theta)      (m != 0, j odd)
    """
    n, m = noll_to_nm(j)
    radial = radial_polynomial(n, m, rho)
    if m == 0:
        return np.sqrt(n + 1.0) * radial
    angular = np.cos(m * theta) if j % 2 == 0 else np.sin(m * theta)
    return np.sqrt(2.0 * (n + 1.0)) * radial * angular


def pupil_grid(n_pix: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rho, theta, mask) on an n_pix x n_pix grid whose edges touch the unit circle."""
    c = (np.arange(n_pix) - (n_pix - 1) / 2) / (n_pix / 2)
    x, y = np.meshgrid(c, c)
    rho = np.hypot(x, y)
    return rho, np.arctan2(y, x), rho <= 1.0


def zernike_basis(j_max: int, n_pix: int) -> tuple[np.ndarray, np.ndarray]:
    """Modes j = 1..j_max on a pupil grid. Returns (basis [j_max, n, n], mask [n, n]).

    Outside the pupil the basis is zero. basis[j-1] is mode j.
    """
    rho, theta, mask = pupil_grid(n_pix)
    basis = np.array([zernike(j, rho, theta) * mask for j in range(1, j_max + 1)])
    return basis, mask


def project(phase: np.ndarray, basis: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zernike coefficients of `phase` (same units as phase): a_j = mean_pupil(phase * Z_j).

    Valid because the modes are orthonormal over the pupil. Works for a single (n, n) phase or
    a stack (..., n, n); returns shape (..., j_max).
    """
    phase = np.asarray(phase)
    return np.tensordot(phase * mask, basis, axes=([-2, -1], [-2, -1])) / mask.sum()


def synthesize(coeffs: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Phase = sum_j a_j Z_j. coeffs shape (..., j_max) -> (..., n, n)."""
    return np.tensordot(coeffs, basis[: coeffs.shape[-1]], axes=([-1], [0]))


def noll_covariance(j_max: int) -> np.ndarray:
    """Noll covariance of Kolmogorov Zernike coefficients, shape (j_max, j_max), in rad^2
    for (D/r0)^(5/3) = 1. Row/column 0 (piston) is zero.

    Noll (1976) Eq. (16):  <a_i a_j> = K delta_z (-1)^((n_i+n_j-2m_i)/2) sqrt((n_i+1)(n_j+1))
        Gamma((n_i+n_j-5/3)/2) / [Gamma((n_i-n_j+17/3)/2) Gamma((n_j-n_i+17/3)/2)
        Gamma((n_i+n_j+23/3)/2)],
    delta_z = 1 when m_i = m_j and (i - j is even or m = 0).
    """
    cov = np.zeros((j_max, j_max))
    nm = [noll_to_nm(j) for j in range(1, j_max + 1)]
    for i in range(2, j_max + 1):
        for j in range(2, j_max + 1):
            (ni, mi), (nj, mj) = nm[i - 1], nm[j - 1]
            if mi != mj or ((i - j) % 2 != 0 and mi != 0):
                continue
            g = gamma_fn((ni + nj - 5 / 3) / 2) / (
                gamma_fn((ni - nj + 17 / 3) / 2)
                * gamma_fn((nj - ni + 17 / 3) / 2)
                * gamma_fn((ni + nj + 23 / 3) / 2)
            )
            cov[i - 1, j - 1] = NOLL_K * (-1) ** ((ni + nj - 2 * mi) // 2) * np.sqrt(
                (ni + 1.0) * (nj + 1.0)
            ) * g
    return cov


def noll_variance(j_max: int, d_over_r0: float = 1.0) -> np.ndarray:
    """Variance of each Zernike coefficient j = 1..j_max [rad^2]: diag(C) (D/r0)^(5/3)."""
    return np.diag(noll_covariance(j_max)) * d_over_r0 ** (5.0 / 3.0)


def noll_residual(j_max: int, d_over_r0: float = 1.0) -> float:
    """Phase variance left after removing modes 1..j_max, Delta_J [rad^2].

    Delta_J = 1.0299 (D/r0)^(5/3) - sum_{j=2..J} <a_j^2>   (piston is removed already).
    This is a small difference of large numbers, so beyond J = 21 (where the sum's 0.2% error in
    K starts to matter) Noll's asymptotic fit Delta_J = 0.2944 J^(-sqrt(3)/2) (D/r0)^(5/3) is used.
    """
    if j_max > 21:
        return float(0.2944 * j_max ** (-np.sqrt(3) / 2) * d_over_r0 ** (5.0 / 3.0))
    left = PISTON_REMOVED_VARIANCE - noll_variance(j_max)[1:].sum()
    return float(left * d_over_r0 ** (5.0 / 3.0))


def zernike_variance_vk(j: int, d_over_r0: float, d_over_l0: float = 0.0) -> float:
    """Variance of Zernike coefficient j for von Karman turbulence [rad^2], by direct integration.

    var_j = int Phi(f) |Q_j(f)|^2 d^2f  with  |Q_j|^2 = (n+1) [2 J_{n+1}(x) / x]^2 (angle-averaged,
    x = pi f D) and the phase PSD Phi = 0.0229 r0^(-5/3) (f^2 + 1/L0^2)^(-11/6).
    `d_over_l0 = D / L0` (0 = Kolmogorov). For Kolmogorov this reproduces Noll's table.
    """
    from scipy.special import jv

    n, _ = noll_to_nm(j)
    # Gauss-Legendre on [a, b] pieces: log-spaced near 0, then pi-wide pieces for the Bessel wiggles
    edges = np.concatenate([np.geomspace(1e-18, np.pi, 60), np.arange(1, 1000) * np.pi])
    gx, gw = np.polynomial.legendre.leggauss(16)
    a, b = edges[:-1, None], edges[1:, None]
    x = (0.5 * (b - a) * gx + 0.5 * (a + b)).ravel()
    w = (0.5 * (b - a) * gw).ravel()
    # f = x / (pi D): in units D = 1, r0 = 1/d_over_r0
    f = x / np.pi
    psd = 0.0229 * d_over_r0 ** (5 / 3) * (f**2 + d_over_l0**2) ** (-11 / 6)
    q2 = (n + 1) * (2 * jv(n + 1, x) / x) ** 2
    # d^2f = 2 pi f df = 2 pi (x / pi) dx / pi = 2 x dx / pi
    return float(np.sum(w * psd * q2 * 2 * x / np.pi))
