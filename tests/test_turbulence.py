import numpy as np
import pytest

from shwfs_lab import turbulence as T

N, DELTA, R0 = 128, 0.04, 0.10  # 5.12 m screen, 4 cm pixels


@pytest.fixture(scope="module")
def kolmogorov_screens():
    rng = np.random.default_rng(1)
    return np.array([T.phase_screen(N, DELTA, R0, np.inf, rng) for _ in range(200)])


def test_structure_function_kolmogorov(kolmogorov_screens):
    seps = np.array([2, 4, 8, 16, 32])  # 8 cm ... 1.3 m
    d_num = T.structure_function(kolmogorov_screens, seps)
    d_th = T.structure_function_theory(seps * DELTA, R0)
    ratio = d_num / d_th
    assert np.all(np.abs(ratio - 1) < 0.10), ratio


def test_piston_removed_variance(kolmogorov_screens):
    # Aperture D = 1 m, i.e. 50 pixels across, in the middle of the screen.
    n_ap = 25  # D = 1 m
    c = N // 2
    y, x = np.mgrid[:N, :N]
    mask = np.hypot(x - c, y - c) <= n_ap / 2
    var = T.aperture_phase_variance(kolmogorov_screens, mask)
    theory = 1.0299 * (n_ap * DELTA / R0) ** (5 / 3)
    assert var == pytest.approx(theory, rel=0.10)


def test_subharmonics_add_low_frequency_power():
    rng = np.random.default_rng(3)
    with_sh = np.array([T.phase_screen(128, 0.04, 0.1, np.inf, rng) for _ in range(60)])
    without = np.array(
        [T.phase_screen(128, 0.04, 0.1, np.inf, rng, subharmonics=False) for _ in range(60)]
    )
    sep = np.array([32])  # large separation (1.6 m), where FFT-only screens fall short
    th = T.structure_function_theory(sep * 0.04, 0.1)
    err_with = abs(T.structure_function(with_sh, sep) / th - 1)
    err_without = abs(T.structure_function(without, sep) / th - 1)
    assert err_with < err_without / 2
    assert err_with < 0.2  # few screens at a large lag: noisy


def test_von_karman_structure_function_matches_numeric_theory():
    L0 = 5.0
    rng = np.random.default_rng(5)
    screens = np.array([T.phase_screen(N, DELTA, R0, L0, rng) for _ in range(150)])
    seps = np.array([2, 8, 32])
    d_num = T.structure_function(screens, seps)
    d_th = T.structure_function_theory(seps * DELTA, R0, L0)
    assert np.all(np.abs(d_num / d_th - 1) < 0.2), d_num / d_th
    # And von Karman is below Kolmogorov at large separations.
    assert d_th[-1] < T.structure_function_theory(seps[-1:] * DELTA, R0)[0]


def test_von_karman_converges_to_kolmogorov_at_small_r():
    r = np.array([0.02])
    vk = T.structure_function_theory(r, R0, L0=1e5)
    ko = T.structure_function_theory(r, R0)
    assert vk[0] == pytest.approx(ko[0], rel=0.02)


def test_r0_wavelength_scaling():
    assert T.r0_at_wavelength(0.1, 500e-9, 1000e-9) == pytest.approx(0.1 * 2**1.2)


def test_reproducible_seed():
    a = T.phase_screen(64, 0.02, 0.1, 20.0, seed=7)
    b = T.phase_screen(64, 0.02, 0.1, 20.0, seed=7)
    assert np.array_equal(a, b)
