"""Load real (or exported) Shack-Hartmann data and reduce it to slopes, wavefront and turbulence.

A recording is one data file plus one JSON metadata file (schema in docs/data-format.md):
  * kind "frames": detector images, shape (T, n_sub*N, n_sub*N), in counts;
  * kind "slopes": slope vectors, shape (T, 2 n_valid): all valid gx then all valid gy, rad/m.
Data files: .npy, .npz (array "data") or .fits (primary HDU). SI units in the metadata.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from shwfs_lab import centroid as C
from shwfs_lab import characterize as Ch
from shwfs_lab import reconstruct as R
from shwfs_lab import temporal as Tp
from shwfs_lab import wfs
from shwfs_lab.config import SystemConfig

REQUIRED = ("kind", "D", "n_subaps", "wavelength", "frame_rate")
N_MODES = 35


@dataclass
class Recording:
    data: np.ndarray
    meta: dict

    @property
    def cfg(self) -> SystemConfig:
        m = self.meta
        return SystemConfig(D=m["D"], n_subaps=m["n_subaps"], wavelength=m["wavelength"],
                            frame_rate=m["frame_rate"],
                            pix_per_subap=m.get("pix_per_subap", 16),
                            oversample=m.get("oversample", 2))


def read_array(path: str | Path) -> np.ndarray:
    """Array from .npy, .npz (key "data") or .fits (primary HDU)."""
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path)
    if path.suffix == ".npz":
        with np.load(path) as z:
            return z["data"]
    if path.suffix.lower() in (".fits", ".fit"):
        from astropy.io import fits

        return np.asarray(fits.getdata(path), dtype=float)
    raise ValueError(f"unsupported file type: {path.suffix}")


def load(data_path: str | Path, meta_path: str | Path | None = None) -> Recording:
    """Read data and metadata (default: the data file name with .json) and check the shapes."""
    data_path = Path(data_path)
    meta_path = Path(meta_path) if meta_path else data_path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED if k not in meta]
    if missing:
        raise ValueError(f"metadata is missing: {', '.join(missing)}")
    rec = Recording(read_array(data_path).astype(float), meta)
    geom = wfs.make_geometry(rec.cfg)
    if meta["kind"] == "frames":
        side = meta["n_subaps"] * meta.get("pix_per_subap", 16)
        want = (side, side)
    elif meta["kind"] == "slopes":
        want = (2 * geom.n_valid,)
    else:
        raise ValueError("kind must be 'frames' or 'slopes'")
    if rec.data.shape[1:] != want:
        raise ValueError(f"data shape {rec.data.shape} does not match (T, {want}) from metadata")
    return rec


def shift_per_gradient(meta: dict) -> float:
    """Detector pixels of spot shift per rad/m of wavefront gradient.

    With a real lens: f * wavelength / (2 pi * pixel_size). Without `focal_length` and
    `pixel_size`, the simulator's sampling (`oversample`) is assumed.
    """
    if "focal_length" in meta and "pixel_size" in meta:
        return meta["focal_length"] * meta["wavelength"] / (2 * np.pi * meta["pixel_size"])
    d = meta["D"] / meta["n_subaps"]
    return meta.get("oversample", 2) * d / (2 * np.pi)


def slopes_from_frames(rec: Recording, reference: np.ndarray | None = None,
                       dark: np.ndarray | None = None, frac: float = 0.1) -> np.ndarray:
    """Thresholded-CoG slopes [rad/m], shape (T, 2 n_valid).

    `reference` is a flat-wavefront detector image (spot zero points). Without it the mean spot
    position over the recording is used, which also removes any STATIC aberration.
    A thresholded CoG over- or under-reads shifts by a constant "optical gain". It is taken from
    metadata "centroid_gain" (measure it on a real bench with a known tilt); otherwise it is
    computed for the simulator's spot size (`oversample`).
    """
    geom = wfs.make_geometry(rec.cfg)
    n, w = rec.meta["n_subaps"], rec.meta.get("pix_per_subap", 16)
    frames = rec.data if dark is None else np.clip(rec.data - dark, 0, None)

    def centroids(img):
        windows = img.reshape(n, w, n, w).transpose(0, 2, 1, 3)
        return C.thresholded_cog(windows, frac=frac)

    xy = np.array([centroids(f) for f in frames])  # (T, 2, n, n)
    if reference is not None:
        ref = np.array(centroids(reference if dark is None else reference - dark))
    else:
        ref = xy.mean(axis=0)
    shift = (xy - ref)[:, :, geom.valid]  # (T, 2, nv)
    gain = rec.meta.get("centroid_gain") or C.optical_gain(geom, "thresholded_cog", frac=frac)
    return shift.reshape(len(frames), -1) / (gain * shift_per_gradient(rec.meta))


def reduce(rec: Recording, **kw) -> dict:
    """Slopes, Zernike coefficients [rad], r0, L0, seeing, wind, tau0 and Greenwood frequency.

    r0 refers to the sensing wavelength. L0 and wind need a long record (hundreds of frames).
    """
    cfg = rec.cfg
    geom = wfs.make_geometry(cfg)
    slopes = rec.data if rec.meta["kind"] == "slopes" else slopes_from_frames(rec, **kw)
    recon = R.modal_reconstructor(R.interaction_matrix(geom, N_MODES), 0.05)
    coeffs = slopes @ recon.T
    gx, gy = (np.zeros((len(slopes), *geom.valid.shape)) for _ in range(2))
    gx[:, geom.valid] = slopes[:, : geom.n_valid]
    gy[:, geom.valid] = slopes[:, geom.n_valid :]
    out = Ch.characterize_static(gx, gy, geom.valid, coeffs, cfg.D, cfg.wavelength)
    speed, direction = Tp.wind_from_slopes(gx, gy, geom.valid, cfg.dt, cfg.subap_size)
    out.update(slopes=slopes, coeffs=coeffs, wind_speed=speed, wind_dir=direction,
               tau0=Tp.tau0(out["r0"], speed),
               greenwood=Tp.greenwood_frequency(out["r0"], speed))
    return out


def save_recording(path: str | Path, data: np.ndarray, meta: dict) -> None:
    """Write data (.npy, .npz or .fits) and its JSON metadata next to it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".npy":
        np.save(path, data)
    elif path.suffix == ".npz":
        np.savez_compressed(path, data=data)
    elif path.suffix == ".fits":
        from astropy.io import fits

        fits.writeto(path, np.asarray(data, np.float32), overwrite=True)
    else:
        raise ValueError(f"unsupported file type: {path.suffix}")
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def export_simulation(path: str | Path, cfg: SystemConfig, n_frames: int, seed: int = 0) -> None:
    """Simulate a noisy detector-frame recording in this format (a stand-in for real data)."""
    geom = wfs.make_geometry(cfg)
    frames = np.array([wfs.detector_frame(img)
                       for _, img in wfs.simulate_frames(geom, n_frames, seed=seed)])
    meta = {"kind": "frames", "D": cfg.D, "n_subaps": cfg.n_subaps,
            "pix_per_subap": cfg.pix_per_subap, "oversample": cfg.oversample,
            "wavelength": cfg.wavelength, "frame_rate": cfg.frame_rate}
    save_recording(path, frames, meta)
