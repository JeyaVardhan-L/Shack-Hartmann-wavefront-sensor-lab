"""System parameters for the whole lab, in one place (SI units unless a name says otherwise)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class SystemConfig:
    """Parameters of the telescope, the SH-WFS and the atmosphere.

    Units: metres, seconds, radians, Hz, photons. Angles on the detector are in pixels.
    """

    # --- telescope / sensor ---
    D: float = 1.0                # telescope pupil diameter [m]
    n_subaps: int = 16            # lenslets across the pupil (n x n grid)
    pix_per_subap: int = 16       # detector pixels across one subaperture window
    oversample: int = 2           # FFT padding so a diffraction-limited spot is >= 2 px wide
    wavelength: float = 500e-9    # sensing wavelength [m]
    # --- atmosphere ---
    r0: float = 0.10              # Fried parameter at `wavelength` [m]
    L0: float = 25.0              # von Karman outer scale [m]  (np.inf = pure Kolmogorov)
    wind_speed: float = 10.0      # frozen-flow wind speed [m/s]
    wind_dir: float = 0.0         # wind direction [rad], 0 = +x
    # --- time / noise ---
    frame_rate: float = 1000.0    # WFS frame rate [Hz]
    photons_per_subap: float = 500.0  # mean detected photons per subaperture per frame
    read_noise: float = 1.0       # detector read noise [e- rms per pixel]
    background: float = 0.0       # background [e- per pixel per frame]
    seed: int = 0                 # RNG seed for reproducibility

    @property
    def subap_size(self) -> float:
        """Lenslet pitch d = D / n_subaps [m]."""
        return self.D / self.n_subaps

    @property
    def dt(self) -> float:
        """Frame period [s]."""
        return 1.0 / self.frame_rate

    def rng(self) -> np.random.Generator:
        """A fresh random generator seeded from `seed`."""
        return np.random.default_rng(self.seed)

    def with_(self, **changes) -> SystemConfig:
        """Return a copy with some fields changed, e.g. cfg.with_(r0=0.05)."""
        return replace(self, **changes)
