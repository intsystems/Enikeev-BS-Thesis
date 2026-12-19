"""Independent high precision checks at cancellation-prone trained-model scales."""

import mpmath as mp
import numpy as np
import pytest

from landscape_mc.objectives.trained_comparison import (
    RestrictedRemainder,
    tanh_remainders,
)


def test_saturated_tanh_increment_is_finite():
    delta, _, _ = tanh_remainders(np.array([40.0]), np.array([-80.0]))
    assert delta[0] == -2


@pytest.mark.parametrize("scale", [1e-10, 1e-6, 0.03, 0.4])
def test_full_tanh_remainder_against_high_precision(scale):
    mp.mp.dps = 70
    x = np.zeros((2, 784))
    x[:, 0] = [0.5, -1.0]
    y = np.array([0.0, 1.0])
    p = {
        "hidden.weight": np.zeros((32, 784)),
        "hidden.bias": np.zeros(32),
        "head.weight": np.zeros((1, 32)),
        "head.bias": np.array([0.1]),
    }
    p["hidden.weight"][0, 0] = 0.4
    p["hidden.bias"][0] = 0.2
    p["head.weight"][0, 0] = 0.7
    u = np.zeros((25153, 1))
    u[0, 0], u[32 * 784, 0], u[32 * 785, 0], u[-1, 0] = 0.6, 0.2, 0.3, 0.1
    u /= np.linalg.norm(u)
    a, b, c, e = map(mp.mpf, u[[0, 32 * 784, 32 * 785, -1], 0])

    def fun(t):
        value = mp.mpf(0)
        for xx, yy in zip(x[:, 0], y):
            s = (
                (mp.mpf(0.7) + c * t)
                * mp.tanh((mp.mpf(0.4) + a * t) * mp.mpf(xx) + mp.mpf(0.2) + b * t)
                + mp.mpf(0.1)
                + e * t
            )
            value += (mp.log(1 + mp.exp(s)) - mp.mpf(yy) * s) / 2
        return (
            value
            + mp.mpf(1e-4)
            * (
                (mp.mpf(0.4) + a * t) ** 2
                + (mp.mpf(0.2) + b * t) ** 2
                + (mp.mpf(0.7) + c * t) ** 2
                + (mp.mpf(0.1) + e * t) ** 2
            )
            / 2
        )

    h = mp.diff(fun, 0, 2)
    assert h > 0
    evaluator = RestrictedRemainder(x, y, p, u, np.array([[float(h)]]), "full_mlp")
    result = evaluator.evaluate(np.array([[scale]]))
    t = mp.mpf(scale)
    # Compare using the rounded saved Hessian, exactly as the production event.
    q = mp.mpf(float(h)) * t * t / 2
    expected = abs(fun(t) - fun(0) - mp.diff(fun, 0) * t - q) / q
    assert result["relative"][0] == pytest.approx(float(expected), rel=2e-6, abs=2e-15)
    assert result["joint"][0] == (float(expected) > 0.1 or 2 * float(q) > 1)


def test_affine_zero_and_saved_quadratic_discrepancy():
    x = np.array([[0.2], [-0.3]])
    p = {"linear.weight": np.array([[0.4]]), "linear.bias": np.array([0.1])}
    u = np.eye(2)
    from scipy.special import expit

    a = np.column_stack((x, np.ones(2)))
    prob = expit(a @ np.array([0.4, 0.1]))
    h = a.T @ ((prob * (1 - prob))[:, None] * a) / 2 + 1e-4 * np.eye(2)
    evaluator = RestrictedRemainder(
        x, np.array([0.0, 1.0]), p, u, h * 1.001, "logistic"
    )
    result = evaluator.evaluate(np.array([[0.0, 0.0], [1e-10, -1e-10]]))
    assert result["relative"][0] == 0
    assert result["relative"][1] == pytest.approx(0.001 / 1.001, abs=1e-10)
