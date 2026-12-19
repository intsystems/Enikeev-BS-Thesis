import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import chi2

from landscape_mc.calibration import (
    angular_grid_calibration,
    binomial_ucb,
    bounded_ucb,
    conditional_moment_bound,
    directional_radius,
    mean_bias_bound,
    mean_scale,
    moment_bound,
    monotone_scale,
    optimized_moment_scale,
    radius_probability,
    rank_one_cubic_probability,
)
from landscape_mc.objectives import family
from landscape_mc.verification import cubic_second_moment


def test_directional_roots_degenerate_and_large():
    np.testing.assert_allclose(directional_radius([0, 2], 0, 0.1), [np.inf, 0.05])
    assert directional_radius(0, 0.25, 1) == 2
    assert directional_radius(0, 0, 1, 3) == 3
    assert directional_radius(1e300, 1, 1) == pytest.approx(1e-300, rel=1e-14, abs=0)
    t = directional_radius(np.array([0, 1, 10.0]), 0.3, 0.1)
    np.testing.assert_allclose(np.array([0, 1, 10.0]) * t + 0.3 * t * t, 0.1)


@pytest.mark.parametrize("d", [1, 2, 20, 100])
def test_quadratic_and_zero_tensor(d):
    assert optimized_moment_scale(d, 0.1, 0.05, 0) == np.inf
    assert conditional_moment_bound(1, d, 0.1, 0) == 0
    assert optimized_moment_scale(d, 0.1, 0.05, 0, r0=2) == pytest.approx(
        2 / np.sqrt(chi2.isf(0.05, d))
    )
    assert optimized_moment_scale(d, 0.1, 0.05, 0, k4=1) == pytest.approx(
        np.sqrt(1.2) / np.sqrt(chi2.isf(0.05, d))
    )


def test_scalar_cubic_exact_and_complete_quartic():
    sigma, psi = 0.12, 0.1
    assert rank_one_cubic_probability(sigma, 1, psi, 2) == pytest.approx(
        chi2.sf((3 * psi / (2 * sigma)) ** 2, 1)
    )
    # Positive rank-one cubic + quartic: half the signs cancel, so envelope
    # can strictly overbound actual failure. Triangle bound holds pointwise.
    f = family("mixed", 2, r0=2)
    x = np.random.default_rng(42).normal(size=(2000, 2)) * 0.2
    t = np.linalg.norm(x, axis=1)
    a = np.abs(f.derivative3(x / t[:, None])) / 3
    assert np.all(np.abs(f.relative(x)) <= a * t + f.k4 * t * t / 12 + 1e-14)


def test_truncated_identity_and_ordering():
    d, ct, sigma, psi, k4, r0 = 5, 0.2, 0.04, 0.1, 0.3, 1.0
    radius = 0.6
    exact = quad(lambda z: sigma**2 * z * chi2.pdf(z, d), 0, (radius / sigma) ** 2)[0]
    assert exact == pytest.approx(sigma**2 * d * chi2.cdf((radius / sigma) ** 2, d + 2))
    plain = moment_bound(sigma, d, psi, ct, k4, radius, False)
    trunc = moment_bound(sigma, d, psi, ct, k4, radius, True)
    cond = conditional_moment_bound(sigma, d, psi, ct, k4, r0)
    assert cond <= trunc + 1e-9 <= plain + 1e-9


def test_conditional_cubic_equals_optimal_truncation():
    for sigma in [0.02, 0.2, 2.0]:
        d, ct, psi = 3, 0.2, 0.1
        r = psi / np.sqrt(ct / d)
        assert conditional_moment_bound(sigma, d, psi, ct) == pytest.approx(
            moment_bound(sigma, d, psi, ct, 0, r), abs=1e-9
        )


def test_monotonicity_and_safe_scale():
    d, psi, eps, ct, k4 = 10, 0.1, 0.01, 0.1, 0.5
    bound = lambda s: conditional_moment_bound(s, d, psi, ct, k4, 2)
    values = [bound(s) for s in np.geomspace(0.001, 2, 15)]
    assert np.all(np.diff(values) >= -1e-9)
    s = monotone_scale(bound, eps)
    assert bound(s) <= eps + 1e-10
    for truncated in [False, True]:
        s = optimized_moment_scale(d, psi, eps, ct, k4, 2, truncated)
        assert bound(s) <= eps + 1e-8
    assert optimized_moment_scale(100, psi, 1e-12, ct, k4, 2) > 0


def test_mean_bounds_exact_radial_sixth_and_cancellation():
    f = family("sixth", 5, r0=2)
    for s in [0.01, 0.3, 1]:
        assert f.exact_mean_bias(s) == pytest.approx(mean_bias_bound(s, 5, 0, 1))
    assert mean_scale(5, 0.1, 0, 1) == pytest.approx((36 / 63) ** 0.25)
    assert mean_scale(5, 0.1, 0, 0) == np.inf
    assert family("cancel_quartic", 5).a4 == 0
    assert family("cancel_quartic", 5).k4 > 0


def test_cp_contractions_dense_and_rotation():
    f = family("rotated_mixed", 3)
    t = np.einsum("m,mi,mj,mk->ijk", f.cubic, f.directions, f.directions, f.directions)
    assert f.ct == pytest.approx(cubic_second_moment(t) / (9 * 5 * 7))
    q, _ = np.linalg.qr(np.random.default_rng(8).normal(size=(3, 3)))
    from landscape_mc.objectives import Polynomial

    rotated = Polynomial(f.directions @ q, f.cubic, f.quartic)
    assert rotated.ct == pytest.approx(f.ct)
    probes = np.random.default_rng(3).normal(size=(100, 3))
    np.testing.assert_allclose(
        rotated.derivative3(probes), f.derivative3(probes @ q.T), atol=1e-13
    )


def test_statistical_procedures_and_grid():
    assert binomial_ucb(0, 100, 0.05) == pytest.approx(1 - 0.05**0.01)
    assert binomial_ucb(100, 100, 0.05) == 1
    x = np.array([0.1, 0.3, 0.2, 0.4])
    assert bounded_ucb(x, 0.05, 10) >= bounded_ucb(x, 0.05, 1)
    assert bounded_ucb(np.zeros(100), 0.05, method="hoeffding") == pytest.approx(
        np.sqrt(np.log(20) / 200)
    )
    # Same probes with finite-grid union bounds, no pointwise post-selection CI.
    scales = np.geomspace(0.001, 1, 20)
    s, bounds = angular_grid_calibration(
        np.full(2000, 1 / 3), 1, 0.1, 0.05, 0, np.inf, scales, 0.01
    )
    assert np.all(np.diff(bounds) >= -1e-14)
    assert s == max(scales[bounds <= 0.05])
    assert chi2.sf((0.3 / s) ** 2, 1) <= 0.05
    assert radius_probability(1, 0, 2) == 0


@pytest.mark.parametrize(
    "call",
    [
        lambda: directional_radius(-1, 0, 0.1),
        lambda: optimized_moment_scale(0, 0.1, 0.05, 0.2),
        lambda: bounded_ucb([np.nan], 0.1),
        lambda: conditional_moment_bound(-1, 2, 0.1, 1),
    ],
)
def test_invalid_inputs(call):
    with pytest.raises(ValueError):
        call()


def test_local_mean_tail_and_subnormal_root():
    from landscape_mc.calibration import local_mean_bias_bound

    smallest = np.nextafter(0.0, 1.0)
    assert directional_radius(smallest, smallest, smallest) == pytest.approx(
        (np.sqrt(5) - 1) / 2
    )
    sigmas = np.geomspace(0.01, 0.3, 10)
    values = [local_mean_bias_bound(s, 5, 1, 2, 2, 1, 0.2, True) for s in sigmas]
    assert np.all(np.diff(values) > 0)
    for s in sigmas:
        assert local_mean_bias_bound(s, 5, 1, 2, 2, 1, 0.2) <= local_mean_bias_bound(
            s, 5, 1, 2, 2, 1, 0.2, True
        )
    assert local_mean_bias_bound(0.1, 5, 1, 2, np.inf, 1, 0) == pytest.approx(
        mean_bias_bound(0.1, 5, 1, 2)
    )


def test_local_mean_extreme_scale_validation():
    from landscape_mc.calibration import local_mean_bias_bound

    assert local_mean_bias_bound(1e-300, 2, 1, 1, 1, 1, 1) == 0
    with pytest.raises(ValueError):
        local_mean_bias_bound(0.1, 2, np.nan, 1, 1, 1, 1)
