import numpy as np
import pytest

from shwfs_lab.config import SystemConfig
from shwfs_lab.ml import baselines as B
from shwfs_lab.ml.dataset import N_MODES, Dataset, build_dataset

CFG = SystemConfig(r0=0.1, L0=25.0)


@pytest.fixture(scope="module")
def small():
    return build_dataset(CFG, 120, seed=5)


def test_dataset_shapes_and_units(small):
    assert small.slopes.shape == (120, 2, 16, 16)
    assert small.coeffs.shape == (120, N_MODES)
    assert np.all(small.slopes[:, :, ~small.valid] == 0)       # unused lenslets are zeroed
    assert 30 <= np.exp(small.log_photons).min() and np.exp(small.log_photons).max() <= 3000
    # turbulence at D/r0 = 10: the tilts dominate (Noll: sigma_tilt ~ 3 rad at D/r0=10)
    assert 1.5 < small.coeffs[:, 0].std() < 5.0
    # the first 20 modes carry a Kolmogorov variance of ~ 1.03*(D/r0)^(5/3) minus the residual
    assert 3.0 < np.sqrt((small.coeffs**2).sum(1).mean()) < 7.0


def test_dataset_is_reproducible_and_saves(tmp_path):
    a, b = build_dataset(CFG, 6, seed=1), build_dataset(CFG, 6, seed=1)
    assert np.array_equal(a.coeffs, b.coeffs) and np.array_equal(a.slopes, b.slopes)
    a.save(str(tmp_path / "x.npz"))
    c = Dataset.load(str(tmp_path / "x.npz"))
    assert np.array_equal(a.slopes, c.slopes) and np.array_equal(a.valid, c.valid)


def test_slopes_follow_the_tilt_with_the_right_sign(small):
    # x-tilt coefficient (j=2) must correlate positively with mean x slope
    mean_sx = small.slopes[:, 0][:, small.valid].mean(axis=1)
    assert np.corrcoef(mean_sx, small.coeffs[:, 0])[0, 1] > 0.8


def test_ridge_beats_nothing_and_modal_baseline_runs(small):
    train, test = build_dataset(CFG, 400, seed=7), small
    ridge = B.RidgeBank(train, n_bins=2).predict(test)
    err = np.sqrt(((ridge - test.coeffs) ** 2).sum(1).mean())
    assert err < 0.7 * np.sqrt((test.coeffs**2).sum(1).mean())  # explains most of the variance
    modal = B.modal_baseline(CFG, test)
    assert modal.shape == test.coeffs.shape


def test_cnn_learns_something():
    torch = pytest.importorskip("torch")
    from shwfs_lab.ml import model as M
    train, test = build_dataset(CFG, 300, seed=11), build_dataset(CFG, 60, seed=12)
    assert M.to_tensor(test).shape == (60, 4, 16, 16)
    net = M.train(train, epochs=6, verbose=False)
    err = np.sqrt(((M.predict(net, test) - test.coeffs) ** 2).sum(1).mean())
    assert err < 0.8 * np.sqrt((test.coeffs**2).sum(1).mean())
    assert isinstance(net, torch.nn.Module)
