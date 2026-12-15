"""Shack-Hartmann wavefront sensor forward model: pupil, lenslets, FFT spot formation, noise.

Conventions (used by every later module):
- Arrays are indexed [row = y, column = x]. The pupil grid is n_pix x n_pix, n_pix = n_subaps * npx
  (npx phase samples per lenslet side), pixel size delta = D / n_pix [m]. Phase is in radians.
- Each lenslet (pitch d = D / n_subaps) forms its spot with an FFT of its own patch of the pupil
  field, zero-padded by `oversample`. The detector window of that lenslet has
  N = npx * oversample = pix_per_subap pixels and the pixel angle is  lambda / (oversample * d).
- A diffraction-limited spot sits at pixel index (N/2, N/2): that is the reference position.
- Spot shift [pixels] relates to the mean wavefront gradient g [rad/m] over the lenslet by
      shift = g * oversample * d / (2 pi),                      (geometric optics)
  because a tilt phase = g x adds  g d / (2 pi)  cycles across the patch, and the padded FFT
  has `oversample` bins per cycle.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from shwfs_lab.config import SystemConfig
from shwfs_lab.turbulence import frozen_flow_series


@dataclass(frozen=True)
class WFSGeometry:
    """Pupil grid and lenslet layout derived from a SystemConfig."""

    cfg: SystemConfig
    npx: int                # phase samples per lenslet side
    n_pix: int              # pupil grid size
    delta: float            # pupil pixel size [m]
    window: int             # detector pixels per lenslet side (N)
    mask: np.ndarray        # (n_pix, n_pix) bool, circular pupil
    fraction: np.ndarray    # (n_sub, n_sub) illuminated fraction of each lenslet
    valid: np.ndarray       # (n_sub, n_sub) bool, lenslets used (fraction >= min_fraction)

    @property
    def n_valid(self) -> int:
        return int(self.valid.sum())

    @property
    def gradient_to_shift(self) -> float:
        """Pixels of spot shift per rad/m of wavefront gradient: oversample * d / (2 pi)."""
        return self.cfg.oversample * self.cfg.subap_size / (2 * np.pi)

    def subap_centres(self) -> tuple[np.ndarray, np.ndarray]:
        """Lenslet centre coordinates (x, y) [m], pupil centre = 0, shape (n_sub, n_sub)."""
        c = (np.arange(self.cfg.n_subaps) - (self.cfg.n_subaps - 1) / 2) * self.cfg.subap_size
        return np.meshgrid(c, c)


def make_geometry(cfg: SystemConfig, min_fraction: float = 0.5) -> WFSGeometry:
    """Build the circular pupil and decide which lenslets are illuminated enough to use."""
    if cfg.pix_per_subap % cfg.oversample:
        raise ValueError("pix_per_subap must be a multiple of oversample")
    npx = cfg.pix_per_subap // cfg.oversample
    n_pix = cfg.n_subaps * npx
    c = (np.arange(n_pix) - (n_pix - 1) / 2) / (n_pix / 2)
    x, y = np.meshgrid(c, c)
    mask = np.hypot(x, y) <= 1.0
    fraction = mask.reshape(cfg.n_subaps, npx, cfg.n_subaps, npx).mean(axis=(1, 3))
    return WFSGeometry(cfg, npx, n_pix, cfg.D / n_pix, cfg.pix_per_subap, mask, fraction,
                       fraction >= min_fraction)


def _to_patches(a: np.ndarray, geom: WFSGeometry) -> np.ndarray:
    """(n_pix, n_pix) -> (n_sub, n_sub, npx, npx) patches, one per lenslet."""
    n, p = geom.cfg.n_subaps, geom.npx
    return a.reshape(n, p, n, p).transpose(0, 2, 1, 3)


def spot_images(phase: np.ndarray, geom: WFSGeometry) -> np.ndarray:
    """Noiseless spot images, shape (n_sub, n_sub, N, N), in photons per pixel.

    For each lenslet: E = A exp(i phi) on its patch (A = pupil mask), zero-pad to N x N,
    I = |FFT(E)|^2 (fft-shifted so zero tilt is at index N/2). Each image is scaled so it sums
    to photons_per_subap * (illuminated fraction); unlit lenslets are all zero.
    """
    field = _to_patches(geom.mask * np.exp(1j * phase), geom)
    n_win = geom.window
    spec = np.fft.fftshift(np.fft.fft2(field, s=(n_win, n_win)), axes=(-2, -1))
    img = np.abs(spec) ** 2
    total = img.sum(axis=(-2, -1), keepdims=True)
    flux = geom.cfg.photons_per_subap * geom.fraction[..., None, None]
    return np.where(total > 0, img / np.where(total > 0, total, 1.0) * flux, 0.0)


def add_noise(images: np.ndarray, cfg: SystemConfig, rng: np.random.Generator) -> np.ndarray:
    """Photon noise (Poisson, signal + background) plus Gaussian read noise [e-]. Returns float.

    The background level `cfg.background` is NOT subtracted; centroiders must handle it.
    """
    out = rng.poisson(images + cfg.background).astype(float)
    if cfg.read_noise > 0:
        out += rng.normal(0.0, cfg.read_noise, size=images.shape)
    return out


def measure(phase: np.ndarray, geom: WFSGeometry, rng: np.random.Generator | None = None
            ) -> np.ndarray:
    """One WFS exposure: spot images with noise (if `rng` is given), shape (n_sub, n_sub, N, N)."""
    img = spot_images(phase, geom)
    return img if rng is None else add_noise(img, geom.cfg, rng)


def detector_frame(images: np.ndarray) -> np.ndarray:
    """Tile the per-lenslet windows into one detector image (n_sub*N, n_sub*N)."""
    n, _, w, _ = images.shape
    return images.transpose(0, 2, 1, 3).reshape(n * w, n * w)


def mean_gradient(phase: np.ndarray, geom: WFSGeometry) -> tuple[np.ndarray, np.ndarray]:
    """True mean wavefront gradient (gx, gy) [rad/m] over each lenslet, each (n_sub, n_sub).

    Central differences of the phase, averaged over the lit pixels of the lenslet.
    """
    gy, gx = np.gradient(phase, geom.delta)
    w = _to_patches(geom.mask.astype(float), geom)
    norm = np.maximum(w.sum(axis=(-2, -1)), 1)
    return tuple((_to_patches(g * geom.mask, geom).sum(axis=(-2, -1)) / norm) for g in (gx, gy))


def simulate_frames(
    geom: WFSGeometry, n_frames: int, noisy: bool = True, layers=None, seed: int | None = None
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (phase [rad], spot images) for a frozen-flow time series of n_frames frames.

    Turbulence follows cfg.r0, cfg.L0, cfg.wind_speed/dir sampled at cfg.frame_rate.
    """
    cfg = geom.cfg
    seed = cfg.seed if seed is None else seed
    phases = frozen_flow_series(
        geom.n_pix, geom.delta, n_frames, cfg.dt, cfg.r0, cfg.L0, layers=layers,
        wind_speed=cfg.wind_speed, wind_dir=cfg.wind_dir, seed=seed,
    )
    rng = np.random.default_rng(seed + 1)
    for phi in phases:
        yield phi, measure(phi, geom, rng if noisy else None)


def spots_from_shifts(
    shift_x: np.ndarray, shift_y: np.ndarray, geom: WFSGeometry, flux: float | None = None
) -> np.ndarray:
    """Spot images of FULLY lit lenslets that are shifted by given sub-pixel amounts.

    shift_x, shift_y: arrays of shape (M,) in detector pixels. Returns (M, N, N) in photons.
    Same physics as `spot_images` (a pure tilt on a full square patch), but for any number of
    independent trials. Used for centroid tests and benchmarks.
    """
    sx, sy = np.atleast_1d(shift_x), np.atleast_1d(shift_y)
    n = np.arange(geom.npx)
    # tilt phase giving a shift of s pixels: 2 pi s n / N per phase sample
    px = np.exp(2j * np.pi * sx[:, None] * n / geom.window)  # (M, npx)
    py = np.exp(2j * np.pi * sy[:, None] * n / geom.window)
    field = py[:, :, None] * px[:, None, :]
    spec = np.fft.fftshift(np.fft.fft2(field, s=(geom.window, geom.window)), axes=(-2, -1))
    img = np.abs(spec) ** 2
    flux = geom.cfg.photons_per_subap if flux is None else flux
    return img / img.sum(axis=(-2, -1), keepdims=True) * flux
