import numpy as np
from scipy.integrate import quad
from scipy.optimize._numdiff import approx_derivative
from scipy.special import expit
from scipy.stats import chi2

from landscape_mc.objectives.logistic_cpu import (
    C3,
    centered_remainder,
    events,
    fourth_interval,
    hessian,
    lipschitz,
    objective,
)


def test_derivatives_and_whitening():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 4))
    y = rng.integers(0, 2, 40)
    w = rng.normal(size=4)
    _f, g = objective(w, x, y, 0.01)
    np.testing.assert_allclose(
        g,
        approx_derivative(lambda v: objective(v, x, y, 0.01)[0], w).ravel(),
        atol=2e-10,
    )
    H = hessian(w, x, 0.01)
    np.testing.assert_allclose(
        H, approx_derivative(lambda v: objective(v, x, y, 0.01)[1], w), atol=2e-10
    )
    e, V = np.linalg.eigh(H)
    W = (V / np.sqrt(e)) @ V.T
    np.testing.assert_allclose(W @ H @ W, np.eye(4), atol=2e-14)
    assert np.linalg.norm(hessian(w + 0.01, x, 0.01) - H, 2) <= lipschitz(x) * 0.02
    sigma = 0.3 * e[0] / lipschitz(x) / np.sqrt(chi2.isf(0.05, 4))
    assert abs(chi2.sf((0.3 * e[0] / lipschitz(x) / sigma) ** 2, 4) - 0.05) < 1e-14
    np.testing.assert_allclose(np.trace(H @ (sigma**2 * W @ W.T)) / 2, 4 * sigma**2 / 2)


def test_stable_remainder_against_integrated_third_derivative():
    s = np.array([-5.0, -0.2, 0.0, 2.0])
    for h in [1e-10, 1e-5, 0.099, 0.101, -0.4, 2.0]:

        def third(t):
            p = expit(t)
            return p * (1 - p) * (1 - 2 * p)

        truth = np.array(
            [
                h**3
                / 2
                * quad(
                    lambda t, v=v, h=h: (1 - t) ** 2 * third(v + t * h),
                    0,
                    1,
                    epsabs=1e-15,
                )[0]
                for v in s
            ]
        )
        actual = centered_remainder(s, np.full((4, 1), h))[:, 0]
        np.testing.assert_allclose(actual, truth, rtol=3e-8, atol=2e-15 * abs(h) ** 3)


def test_interval_enclosures_and_cubic():
    rng = np.random.default_rng(5)
    s = rng.normal(size=30)
    v = rng.normal(size=(30, 7))
    p = expit(s)
    t3 = np.mean((p * (1 - p) * (1 - 2 * p))[:, None] * v**3, axis=0)
    h = 1e-3
    numerical = 6 * np.mean(centered_remainder(s, h * v), axis=0) / h**3
    np.testing.assert_allclose(numerical, t3, atol=0.001)
    bound = fourth_interval(s, v, 0.2, 0.6)
    for t in np.linspace(0.2, 0.6, 101):
        pp = expit(s[:, None] + t * v)
        deriv = pp * (1 - pp) * (1 - 6 * pp + 6 * pp**2)
        assert np.max(np.abs(deriv)) <= 0.125 + 1e-15
        assert np.all(np.abs(np.mean(deriv * v**4, axis=0)) <= bound + 1e-14)
    grid = np.linspace(-10, 10, 10001)
    pp = expit(grid)
    assert np.max(np.abs(pp * (1 - pp) * (1 - 2 * pp))) <= C3
    assert np.all(
        fourth_interval(s, v, 0, 0.2) <= fourth_interval(s, v, 0, 0.6) + 1e-14
    )
    e, er, loc = events(s, v, np.ones(7), 0.0)
    assert not np.any(e) and not np.any(er | loc)
