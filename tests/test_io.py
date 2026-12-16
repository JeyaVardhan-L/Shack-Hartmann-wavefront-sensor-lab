import json

import numpy as np
import pytest

from shwfs_lab import io as IO
from shwfs_lab import wfs
from shwfs_lab.config import SystemConfig

CFG = SystemConfig(r0=0.12, L0=25.0, wind_speed=12.0, photons_per_subap=1000.0, read_noise=1.0,
                   background=0.0)


@pytest.mark.parametrize("suffix", [".npy", ".npz", ".fits"])
def test_round_trip_each_format(tmp_path, suffix):
    if suffix == ".fits":
        # astropy's compiled FITS module cannot load from very deep folders on Windows
        pytest.importorskip("astropy.io.fits", exc_type=ImportError)
    geom = wfs.make_geometry(CFG)
    data = np.random.default_rng(0).normal(size=(5, 2 * geom.n_valid))
    meta = {"kind": "slopes", "D": 1.0, "n_subaps": 16, "wavelength": 5e-7, "frame_rate": 1000}
    IO.save_recording(tmp_path / f"a{suffix}", data, meta)
    rec = IO.load(tmp_path / f"a{suffix}")
    assert np.allclose(rec.data, data, atol=1e-6) and rec.meta == meta


def test_bad_metadata_and_shape_are_rejected(tmp_path):
    np.save(tmp_path / "a.npy", np.zeros((3, 10)))
    (tmp_path / "a.json").write_text(json.dumps({"kind": "slopes", "D": 1.0}))
    with pytest.raises(ValueError, match="missing"):
        IO.load(tmp_path / "a.npy")
    (tmp_path / "a.json").write_text(json.dumps(
        {"kind": "slopes", "D": 1.0, "n_subaps": 16, "wavelength": 5e-7, "frame_rate": 1000}))
    with pytest.raises(ValueError, match="does not match"):
        IO.load(tmp_path / "a.npy")


def test_lens_parameters_give_the_same_scale_as_oversample():
    meta = {"D": 1.0, "n_subaps": 16, "wavelength": 5e-7}
    d = meta["D"] / 16
    # choose f / pixel_size = oversample * d / wavelength
    lens = {**meta, "pixel_size": 5e-6, "focal_length": 5e-6 * 2 * d / 5e-7}
    assert IO.shift_per_gradient(lens) == pytest.approx(IO.shift_per_gradient(meta))


def test_exported_simulation_is_characterised_correctly(tmp_path):
    IO.export_simulation(tmp_path / "sim.npz", CFG, 300, seed=4)
    out = IO.reduce(IO.load(tmp_path / "sim.npz"))
    assert out["r0"] == pytest.approx(CFG.r0, rel=0.15)
    assert out["wind_speed"] == pytest.approx(CFG.wind_speed, rel=0.2)
    assert abs(np.angle(np.exp(1j * (out["wind_dir"] - CFG.wind_dir)))) < 0.2
    assert out["coeffs"].shape == (300, IO.N_MODES)
