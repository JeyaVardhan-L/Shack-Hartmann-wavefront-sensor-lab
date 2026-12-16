"""Linear reconstructors to compare the network against (same inputs, same truth).

* `modal_baseline`: the classical least-squares modal reconstructor of `reconstruct.py`
  (pseudo-inverse of the geometric interaction matrix; knows nothing about noise or statistics).
* `ridge_baseline`: a linear map slopes -> coefficients fitted on the training set, one per
  photon-level bin. This is the empirical Wiener (MMSE-linear) estimator: it knows the turbulence
  prior and the average noise, so it is the strongest LINEAR competitor. Any gain of the CNN over
  it must come from non-linearity.
"""

from __future__ import annotations

import numpy as np

from shwfs_lab import reconstruct as R
from shwfs_lab import wfs
from shwfs_lab.config import SystemConfig
from shwfs_lab.ml.dataset import N_MODES, Dataset


def flat_slopes(ds: Dataset) -> np.ndarray:
    """(n, 2 n_valid) valid-lenslet slopes [px]: x then y, as in `slope_vector`."""
    v = ds.valid
    return np.concatenate([ds.slopes[:, 0][:, v], ds.slopes[:, 1][:, v]], axis=1)


def modal_baseline(cfg: SystemConfig, ds: Dataset, rcond: float = 0.05) -> np.ndarray:
    """Classical pseudo-inverse reconstruction of every sample, coefficients [rad]."""
    geom = wfs.make_geometry(cfg)
    recon = R.modal_reconstructor(R.interaction_matrix(geom, N_MODES), rcond)
    return (flat_slopes(ds) / geom.gradient_to_shift) @ recon.T


class RidgeBank:
    """Per-photon-bin ridge regressions (edges in log photons)."""

    def __init__(self, ds: Dataset, n_bins: int = 4, ridge: float = 1e-2):
        self.edges = np.quantile(ds.log_photons, np.linspace(0, 1, n_bins + 1)[1:-1])
        x, y = flat_slopes(ds), ds.coeffs
        b = np.digitize(ds.log_photons, self.edges)
        self.w = []
        for k in range(n_bins):
            xk, yk = x[b == k], y[b == k]
            gram = xk.T @ xk + ridge * len(xk) * np.eye(xk.shape[1])
            self.w.append(np.linalg.solve(gram, xk.T @ yk))

    def predict(self, ds: Dataset) -> np.ndarray:
        x = flat_slopes(ds)
        b = np.digitize(ds.log_photons, self.edges)
        out = np.zeros((len(x), N_MODES))
        for k, w in enumerate(self.w):
            out[b == k] = x[b == k] @ w
        return out
