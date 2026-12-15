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


def test_frozen_flow_integer_shift_is_exact():
    # v dt = 2 pixels per frame along +x: frame k is frame 0 moved 2k pixels to the right.
    delta, dt = 0.05, 0.01
    v = 2 * delta / dt
    s = T.frozen_flow_series(32, delta, 4, dt, 0.1, 20.0, wind_speed=v, wind_dir=0.0, seed=2)
    assert np.allclose(s[1][:, 2:], s[0][:, :-2], atol=1e-9)
    assert np.allclose(s[3][:, 6:], s[0][:, :-6], atol=1e-9)


def test_frozen_flow_wind_direction_up():
    delta, dt = 0.05, 0.01
    v = 3 * delta / dt
    s = T.frozen_flow_series(32, delta, 3, dt, 0.1, 20.0, wind_speed=v, wind_dir=np.pi / 2, seed=4)
    assert np.allclose(s[1][3:, :], s[0][:-3, :], atol=1e-9)  # moves along +y (row index)


def test_taylor_temporal_structure_function():
    # D_t(tau) must equal 6.88 (v tau / r0)^(5/3) for Kolmogorov turbulence.
    delta, dt, v, r0 = 0.04, 0.004, 10.0, 0.1  # v dt = 1 pixel
    d_t = []
    for seed in range(8):
        s = T.frozen_flow_series(16, delta, 64, dt, r0, np.inf, wind_speed=v, seed=seed)
        d_t.append([np.mean((s[lag:] - s[:-lag]) ** 2) for lag in (2, 4, 8, 16)])
    d_t = np.mean(d_t, axis=0)
    th = T.structure_function_theory(v * dt * np.array([2, 4, 8, 16]), r0)
    assert np.all(np.abs(d_t / th - 1) < 0.2), d_t / th


def test_two_layers_have_correct_total_strength():
    # Two layers, weights 0.5/0.5, each with r0 * 0.5^(-3/5): D(r) must stay 6.88 (r/r0)^(5/3).
    delta, r0 = 0.05, 0.1
    d = []
    for seed in range(12):
        s = T.frozen_flow_series(
            48, delta, 2, 0.01, r0, np.inf, layers=[(0.5, 5.0, 0.0), (0.5, 15.0, 1.0)], seed=seed
        )
        d.append(T.structure_function(s[:1], np.array([4, 8])))
    th = T.structure_function_theory(np.array([4, 8]) * delta, r0)
    assert np.all(np.abs(np.mean(d, axis=0) / th - 1) < 0.2)


def test_layer_weights_must_sum_to_one():
    with pytest.raises(ValueError):
        T.frozen_flow_series(8, 0.05, 2, 0.01, 0.1, layers=[(0.5, 5.0, 0.0)])
