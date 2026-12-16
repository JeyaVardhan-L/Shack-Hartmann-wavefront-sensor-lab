"""Image-quality metrics: residual RMS in nm, Strehl ratio (Marechal and PSF peak), PSF.

Phase is in radians at the sensing wavelength; 1 rad = wavelength / (2 pi) of optical path.
"""

from __future__ import annotations

import numpy as np


def rad_to_nm(rad: float, wavelength: float) -> float:
    """Optical path difference [nm] for a phase [rad]: lambda / (2 pi) * rad."""
    return float(rad * wavelength / (2 * np.pi) * 1e9)


def residual_rms_rad(phase: np.ndarray, mask: np.ndarray) -> float:
    """RMS of the phase inside the pupil with piston removed [rad]."""
    v = phase[mask]
    return float(np.sqrt(np.mean((v - v.mean()) ** 2)))


def residual_rms_nm(phase: np.ndarray, mask: np.ndarray, wavelength: float) -> float:
    """Same as `residual_rms_rad`, in nm of wavefront error."""
    return rad_to_nm(residual_rms_rad(phase, mask), wavelength)


def strehl_marechal(rms_rad: float) -> float:
    """Marechal approximation  S = exp(-sigma^2)  (sigma in rad; good for sigma < ~1 rad)."""
    return float(np.exp(-rms_rad**2))


def psf(phase: np.ndarray, mask: np.ndarray, pad: int = 4) -> np.ndarray:
    """Point spread function, normalised to the PEAK of the diffraction-limited PSF, so
    psf.max() is the Strehl ratio. Field = mask * exp(i phase), zero-padded `pad` times,
    I = |FFT|^2, centred. Shape (pad n, pad n)."""
    n = phase.shape[0]
    field = np.zeros((pad * n, pad * n), complex)
    field[:n, :n] = mask * np.exp(1j * phase)
    ref = np.zeros_like(field)
    ref[:n, :n] = mask
    ideal_peak = np.abs(np.fft.fft2(ref)).max() ** 2
    return np.fft.fftshift(np.abs(np.fft.fft2(field)) ** 2) / ideal_peak


def strehl_psf(phase: np.ndarray, mask: np.ndarray, pad: int = 4) -> float:
    """Strehl ratio as the PSF peak divided by the diffraction-limited peak. (The peak of the
    aberrated PSF, wherever it lies, so tilt does not reduce it.)"""
    return float(psf(phase, mask, pad).max())


def servo_lag_variance(f_greenwood: float, f_3db: float) -> float:
    """Temporal (servo-lag) phase variance [rad^2] of an AO loop: (f_G / f_3dB)^(5/3)."""
    return float((f_greenwood / f_3db) ** (5.0 / 3.0))
