from pathlib import Path

import numpy as np
import pytest

from shwfs_lab import ao_loop as A
from shwfs_lab import demo
from shwfs_lab.config import SystemConfig

CFG = SystemConfig(r0=0.12, L0=25.0, wind_speed=10.0, photons_per_subap=1000.0, read_noise=1.0,
                   background=0.0)


@pytest.fixture(scope="module")
def run():
    return demo.run_demo(CFG, gain=0.6, latency=1, n_frames=20)


def test_demo_run_corrects_and_records_commands(run):
    geom, dm, _ = A.build_system(CFG)
    assert run["residual"].shape == (20, geom.n_pix, geom.n_pix)
    assert run["commands"].shape == (20, dm.n_act)
    assert np.all(run["commands"][0] == 0) and np.abs(run["commands"][-1]).max() > 0
    assert run["strehl"][-5:].mean() > 3 * run["strehl_open"][-5:].mean()


def test_open_loop_leaves_the_dm_flat():
    out = demo.run_demo(CFG, n_frames=4, closed=False)
    assert np.all(out["commands"] == 0)
    assert np.allclose(out["rms_nm"], out["rms_nm_open"])


@pytest.mark.parametrize("method", demo.RECONSTRUCTORS)
def test_frame_view(run, method):
    view = demo.frame_view(CFG, run["residual"][-1], method)
    assert view["detector"].shape == (256, 256)
    assert np.isfinite(view["wavefront"]).any()
    assert 0 < view["psf"].max() <= 1.0001


def test_command_map_places_every_actuator():
    dm = A.build_system(CFG)[1]
    grid = demo.command_map(CFG, np.arange(dm.n_act, dtype=float))
    assert np.sum(np.isfinite(grid)) == dm.n_act
    with pytest.raises(ValueError):
        demo.frame_view(CFG, np.zeros((128, 128)), "nope")


def test_dashboard_script_runs():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"
    at = AppTest.from_file(str(app), default_timeout=240).run()
    assert not at.exception
    assert [m.label for m in at.metric][:2] == ["Strehl", "residual RMS [nm]"]
