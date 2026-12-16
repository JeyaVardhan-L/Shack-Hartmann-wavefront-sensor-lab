import numpy as np
import pytest

from shwfs_lab import ao_loop as A
from shwfs_lab import dm as D
from shwfs_lab.config import SystemConfig
from shwfs_lab.ml import predictor as P

CFG = SystemConfig(r0=0.12, L0=25.0, wind_speed=15.0)
SYS = A.build_system(CFG)


@pytest.fixture(scope="module")
def pairs():
    train = P.make_pairs(P.pol_sequences(CFG, SYS, 8, 120, seed=1))
    test = P.make_pairs(P.pol_sequences(CFG, SYS, 2, 120, seed=77))
    return train, test


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def test_projector_is_idempotent_and_seen_commands_are_recovered():
    proj = P.projector(SYS)
    assert np.allclose(proj @ proj, proj, atol=1e-6)
    geom, dm, cmat = SYS
    u = proj @ np.random.default_rng(0).normal(0, 0.05, dm.n_act)
    assert np.allclose(cmat @ (D.slope_response(dm, geom) @ u), u, atol=1e-8)


def test_pairs_layout():
    t = np.arange(10 * 3).reshape(10, 3).astype(float)
    x, y = P.make_pairs([t], latency=2, history=4)
    assert x.shape == (5, 4, 3)
    assert np.array_equal(x[0, 0], t[3]) and np.array_equal(x[0, 3], t[0])  # newest first
    assert np.array_equal(y[0], t[5] - t[3])


def test_linear_predictor_works_for_one_wind_but_not_for_all_winds(pairs):
    # A fixed linear filter can follow ONE wind. Averaged over every direction it cannot: which
    # neighbour to copy from depends on the wind, and that choice is not linear in the data.
    wind = (15.0, 0.7)
    x, y = P.make_pairs(P.pol_sequences(CFG, SYS, 8, 150, seed=2, wind=wind))
    xt, yt = P.make_pairs(P.pol_sequences(CFG, SYS, 2, 120, seed=88, wind=wind))
    one = P.LinearPredictor(x, y, ridge=0.03)
    assert mse(one(xt), yt) < 0.7 * mse(0 * yt, yt)
    (xm, ym), (xmt, ymt) = pairs
    mixed = P.LinearPredictor(xm, ym, ridge=1.0)
    assert mse(mixed(xmt), ymt) > 0.8 * mse(0 * ymt, ymt)


def test_actuator_grid_index_is_one_to_one():
    rows, cols = P.actuator_index(SYS[1])
    assert len(set(zip(rows, cols, strict=True))) == SYS[1].n_act
    assert rows.min() >= 0 and cols.max() < SYS[1].n_act_side


def test_cnn_predictor_learns(pairs):
    pytest.importorskip("torch")
    (x, y), (xt, yt) = pairs
    pred = P.CNNPredictor(SYS[1], x, y, epochs=12)
    out = pred(xt)
    assert out.shape == yt.shape
    assert mse(out, yt) < 0.85 * mse(0 * yt, yt)  # tiny training set


def test_controller_without_prediction_matches_static_correction():
    # a static aberration: POL control converges to it like an integrator
    from shwfs_lab import reconstruct as R
    geom = SYS[0]
    static = R.coefficients_to_phase(np.random.default_rng(3).normal(size=9), geom)
    ctrl = P.PredictiveController(P.projector(SYS), None, alpha=0.8)
    res = A.run_loop(CFG, A.LoopConfig(slope_noise_px=0.0, latency=2),
                     np.repeat(static[None], 30, axis=0), system=SYS, controller=ctrl)
    assert res.rms_nm[-1] < 0.1 * res.rms_nm[0]
