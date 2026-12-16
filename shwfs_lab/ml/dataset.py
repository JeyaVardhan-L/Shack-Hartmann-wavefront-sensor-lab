"""Training-set builder: random turbulence -> noisy spot images -> centroid slopes -> Zernike truth.

One sample = (slope map, photon level, Zernike coefficients). Slopes come from the full spot
image pipeline (photon + read noise, thresholded CoG) so the noise is the real, non-Gaussian
kind, not an idealised additive model. Units: slope maps in detector pixels of spot shift
(multiply by 1 / geom.gradient_to_shift for rad/m); coefficients in radians of wavefront.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from shwfs_lab import centroid as C
from shwfs_lab import wfs
from shwfs_lab.config import SystemConfig
from shwfs_lab.turbulence import phase_screen
from shwfs_lab.zernike import project, zernike_basis

N_MODES = 20  # Zernike j = 2 .. 21
_CENTROID_KW = {"frac": 0.1}


@dataclass
class Dataset:
    """slopes (n, 2, n_sub, n_sub) [px], log_photons (n,), coeffs (n, N_MODES) [rad]."""

    slopes: np.ndarray
    log_photons: np.ndarray
    coeffs: np.ndarray
    valid: np.ndarray  # (n_sub, n_sub) bool: lenslets used

    def save(self, path: str) -> None:
        np.savez_compressed(path, slopes=self.slopes, log_photons=self.log_photons,
                            coeffs=self.coeffs, valid=self.valid)

    @staticmethod
    def load(path: str) -> Dataset:
        z = np.load(path)
        return Dataset(z["slopes"], z["log_photons"], z["coeffs"], z["valid"])


def build_dataset(
    cfg: SystemConfig, n_samples: int, photons: tuple[float, float] = (30.0, 3000.0),
    seed: int = 0,
) -> Dataset:
    """Simulate `n_samples` independent exposures; photons per lenslet log-uniform in `photons`."""
    rng = np.random.default_rng(seed)
    geom = wfs.make_geometry(cfg)
    ref = C.reference_centroids(geom, "thresholded_cog", **_CENTROID_KW)
    gain = C.optical_gain(geom, "thresholded_cog", **_CENTROID_KW)
    basis, mask = _basis(geom)
    slopes = np.zeros((n_samples, 2, cfg.n_subaps, cfg.n_subaps), np.float32)
    logp = rng.uniform(np.log(photons[0]), np.log(photons[1]), n_samples)
    coeffs = np.zeros((n_samples, N_MODES), np.float32)
    for i in range(n_samples):
        phase = phase_screen(geom.n_pix, geom.delta, cfg.r0, cfg.L0, seed=rng)
        coeffs[i] = project(phase, basis, mask)
        # spot_images is scaled to cfg.photons_per_subap; rescale to this sample's flux
        clean = wfs.spot_images(phase, geom) * (np.exp(logp[i]) / cfg.photons_per_subap)
        noisy = wfs.add_noise(clean, cfg, rng)
        sx, sy = C.shifts(noisy, ref, "thresholded_cog", **_CENTROID_KW)
        slopes[i, 0] = np.where(geom.valid, sx / gain, 0.0)
        slopes[i, 1] = np.where(geom.valid, sy / gain, 0.0)
    return Dataset(slopes, logp.astype(np.float32), coeffs, geom.valid)


def _basis(geom):
    """Orthonormal Zernike basis j = 2 .. N_MODES+1 on the pupil grid and the pupil mask."""
    full, mask = zernike_basis(N_MODES + 1, geom.n_pix)
    return full[1:], mask
