"""Remote-only numerical tests for refinement theory; not run during preparation."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import chi2

from landscape_mc.calibration import directional_radius
from landscape_mc.calibration.continuous_calibration import continuous_scale
from landscape_mc.calibration.integral_remainder import (
    integral_radius,
    piecewise_remainder,
)
from landscape_mc.calibration.radius_dependent import (
    prefix_radius,
    radius_dependent_radius,
)
from landscape_mc.calibration.uniform_confidence import (
    DKWRadiusBound,
    allocate_confidence,
    dkw_correction,
    radius_survival,
)


def test_constant_reduction_and_zero_cases():
    a = np.array([0.0, 0.1, 0.4])
    k = np.array([0.0, 2.0, 0.0])
    expected = directional_radius(a, k / 12, 0.1, 1)
    actual = radius_dependent_radius(a, lambda t: k, 0.1, 1)
    assert_allclose(actual, expected, rtol=2e-14)
    assert_allclose(integral_radius(a, [0, 1], k[:, None], 0.1), expected, rtol=2e-14)
    assert piecewise_remainder(0, 0, [0, 1], [3]) == 0
    assert prefix_radius(lambda t: t, 0.1, 0) == 0


def test_radius_dependent_dominance_and_prefix():
    a = np.array([0.0, 0.15, 0.5])
    local = radius_dependent_radius(a, lambda t: 1 + t, 0.1, 1)
    fixed = directional_radius(a, 2 / 12, 0.1, 1)
    assert np.all(local >= fixed - 1e-14)
    for fraction in np.linspace(0, 1, 101):
        t = fraction * local
        assert np.all(a * t + (1 + t) * t * t / 12 <= 0.1 + 1e-15)


def test_nonmonotone_endpoint_counterexample():
    # Endpoint accuracy of a signed cubic-plus-quartic does not certify prefix.
    # F(t)=t²/2+t³-t⁴ gives e(t)=2t|1-t|: e(1)=0, e(.5)=.5.
    error = lambda t: 2 * t * abs(1 - t)
    assert error(1) < 0.1 < error(0.5)


def test_integral_kernel_constant_and_monotonicity():
    edges = [0, 0.1, 0.7, 1]
    radii = np.linspace(0, 1, 501)
    constant = piecewise_remainder(radii, 0.3, edges, [2, 2, 2])
    assert_allclose(constant, 0.3 * radii + radii**2 / 6, atol=1e-15)
    # Interval envelopes need not increase radially for integral monotonicity.
    varying = piecewise_remainder(radii, 0, edges, [7, 0.1, 3])
    assert np.all(np.diff(varying) >= -1e-15)
    assert np.all(varying <= 7 * radii**2 / 12 + 1e-15)


def test_piecewise_strict_improvement_and_exact_polynomial():
    # f''''=1 on [0,.5] and 0 after. Integral is strictly below sup at 1.
    result = piecewise_remainder(1, 0, [0, 0.5, 1], [1, 0])
    assert_allclose(result, (1 - 0.5**4) / 12)
    assert result < 1 / 12
    assert integral_radius(0, [0, 0.5, 1], [1, 0], 0.08) == 1
    assert directional_radius(0, 1 / 12, 0.08, 1) < 1


def test_factorized_kernel_narrow_cell():
    # A thin last cell; direct difference of fourth powers loses precision.
    edges = [0, 0.5, 0.5 + 1e-12, 1]
    result = piecewise_remainder(1, 0, edges, [0, 1, 0])
    width = edges[2] - edges[1]
    left, right = 0.5, 1 - edges[2]
    expected = width * (left + right) * (left * left + right * right) / 12
    assert_allclose(result, expected, rtol=1e-15)


@pytest.mark.parametrize(
    "edges,k", [([0, 0, 1], [1, 2]), ([0.1, 1], [1]), ([0, 1], [-1])]
)
def test_invalid_partition(edges, k):
    with pytest.raises(ValueError):
        piecewise_remainder(0.5, 0, edges, k)


def test_dkw_clipping_atoms_and_dominance():
    radii = np.array([0, 0.2, 0.2, 1, np.inf])
    curve = DKWRadiusBound(radii, 3, 0.05)
    additive = DKWRadiusBound(radii, 3, 0.05, clipped=False)
    assert curve(0) == 0
    assert radius_survival([0, np.inf], 1, 3).tolist() == [1, 0]
    for sigma in np.geomspace(1e-3, 100, 100):
        assert curve(sigma) <= additive(sigma) + 1e-15
        assert curve.delta <= curve(sigma) <= 1
    assert np.all(np.diff([curve(s) for s in np.geomspace(1e-3, 100, 100)]) >= -1e-15)
    assert_allclose(np.sum(curve.weights), 1 - curve.delta)


def test_dkw_cdf_extremal_distribution_exact_weights():
    radii = [0.2, 0.4, 0.8, np.inf]
    curve = DKWRadiusBound(radii, 2, 0.1)
    cumulative = curve.delta + np.cumsum(curve.weights)
    assert_allclose(cumulative, np.minimum(1, curve.delta + np.arange(1, 5) / 4))
    # The extremal distribution constructed from clipped G_N+delta is itself
    # on the confidence boundary, so its expectation equals the implementation.
    sigma = 0.3
    exact = curve.delta + np.dot(
        curve.weights, chi2.sf((np.array(radii) / sigma) ** 2, 2)
    )
    assert_allclose(curve(sigma), exact)


def test_dkw_minimum_budget_and_confidence_allocation():
    assert dkw_correction(10, 0.05) > 0.05
    budgets = allocate_confidence(0.05, ["local", "integral", "validation"])
    assert_allclose(sum(budgets.values()), 0.05)
    with pytest.raises(ValueError):
        allocate_confidence(0.05, ["a", "a"])
    # A small smoke budget can produce no positive certificate.
    curve = DKWRadiusBound(np.ones(10), 1, 0.05)
    assert continuous_scale(curve, 0.05, d=1, r0=1).sigma == 0


def test_continuous_locality_and_zero_derivatives():
    curve = lambda s: float(radius_survival(1, s, 10))
    result = continuous_scale(curve, 0.05, d=10, r0=1)
    expected = 1 / np.sqrt(chi2.isf(0.05, 10))
    assert result.bound <= 0.05
    assert_allclose(result.sigma, expected, rtol=2e-14)
    quadratic = continuous_scale(lambda s: 0, 0.05, max_scale=123)
    assert quadratic.sigma == 123 and quadratic.status == "search_cap"
    assert continuous_scale(lambda s: 1, 0.05).status == "origin_rejected"


def test_continuous_tiny_scales():
    result = continuous_scale(lambda s: min(1, s / 1e-20), 0.1, initial=1e-20)
    assert 0 < result.sigma <= 1e-21
    assert result.bound <= 0.1


def test_continuous_reject_nonfinite():
    with pytest.raises(ValueError):
        continuous_scale(lambda s: np.nan, 0.1)
