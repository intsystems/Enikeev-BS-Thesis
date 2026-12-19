"""Stable gradient-subtracted remainders for saved affine/tanh restricted models.

NumPy float64, explicit physical restricted coordinates, no derivative envelopes.
The caller supplies the saved orthonormal basis and restricted Hessian.
"""

import math

import numpy as np
from scipy.special import expit

from landscape_mc.objectives.logistic_cpu import centered_remainder


def tanh_remainders(a, h):
    """Return tanh increment minus its first and first-two Taylor terms."""
    t = np.tanh(a)
    first = (1 - t * t) * h
    second = -t * (1 - t * t) * h * h
    denominator = 1 + t * np.tanh(h)
    delta = np.divide(
        np.tanh(h) * (1 - t * t),
        denominator,
        out=np.zeros_like(h),
        where=np.abs(denominator) > 1e-12,
    )
    delta = np.where(np.abs(denominator) > 1e-12, delta, np.tanh(a + h) - t)
    one, two = delta - first, delta - first - second
    # Stable degree12 Taylor evaluation when cancellation would matter.
    coeff = np.array([0.0, 1.0])
    terms = []
    for k in range(1, 13):
        coeff = np.polynomial.polynomial.polymul(
            np.polynomial.polynomial.polyder(coeff), [1.0, 0.0, -1.0]
        )
        if k >= 3:
            terms.append(np.polynomial.polynomial.polyval(t, coeff) / math.factorial(k))
    tail = np.zeros_like(h)
    for term in reversed(terms):
        tail = tail * h + term
    small = np.abs(h) < 0.05
    two = np.where(small, tail * h**3, two)
    one = np.where(small, second + two, one)
    return delta, one, two


class RestrictedRemainder:
    """Batched stable remainder with the actual saved quadratic denominator."""

    def __init__(self, x, y, parameters, basis, hessian, mode, l2=1e-4):
        self.x, self.y, self.p = x, y, parameters
        self.basis, self.H, self.mode, self.l2 = basis, hessian, mode, l2
        self.basis_gram = basis.T @ basis
        if mode == "logistic":
            features = x
            names = ("linear.weight", "linear.bias")
        else:
            self.a = x @ parameters["hidden.weight"].T + parameters["hidden.bias"]
            features = np.tanh(self.a)
            names = ("head.weight", "head.bias")
        self.s = features @ parameters[names[0]][0] + parameters[names[1]][0]
        self.p0 = expit(self.s)
        if mode != "full_mlp":
            self.design = np.column_stack((features, np.ones(len(x)))) @ basis
        else:
            d = basis.shape[1]
            self.hidden = np.einsum(
                "ni,mid->nmd", x, basis[: 32 * 784].reshape(32, 784, d)
            )
            self.hidden += basis[32 * 784 : 32 * 785][None]
            self.head = basis[32 * 785 : 32 * 785 + 32]
            self.bias = basis[-1]

    def evaluate(self, z):
        return self.evaluate_projection(self.project(z), 1.0)

    def project(self, z):
        """Project a fixed Gaussian block once, then reuse it across scales."""
        z = np.asarray(z, dtype=np.float64)
        if z.ndim != 2 or not np.isfinite(z).all():
            raise ValueError("Finite probe matrix required")
        q = np.sum((z @ self.H) * z, axis=1) / 2
        penalty_q = self.l2 * np.sum((z @ self.basis_gram) * z, axis=1) / 2
        result = {"q": q, "penalty_q": penalty_q}
        if self.mode != "full_mlp":
            result["ds"] = self.design @ z.T
        else:
            result["h"] = (self.hidden.reshape(-1, self.H.shape[0]) @ z.T).reshape(
                len(self.x), 32, len(z)
            )
            result["da"] = self.head @ z.T
            result["dc"] = self.bias @ z.T
        return result

    def evaluate_projection(self, projection, sigma):
        """Stable event evaluation; no loss guarantee is substituted for probes."""
        q = projection["q"] * sigma * sigma
        penalty_q = projection["penalty_q"] * sigma * sigma
        if self.mode != "full_mlp":
            ds = projection["ds"] * sigma
            r = np.mean(centered_remainder(self.s, ds), axis=0)
            analytic_q = (
                np.mean(self.p0[:, None] * (1 - self.p0[:, None]) * ds**2, axis=0) / 2
                + penalty_q
            )
        else:
            h = projection["h"] * sigma
            da = projection["da"] * sigma
            dc = projection["dc"] * sigma
            t = np.tanh(self.a)[:, :, None]
            delta, one, two = tanh_remainders(self.a[:, :, None], h)
            w = self.p["head.weight"][0][None, :, None]
            ds1 = np.sum(w * (1 - t * t) * h + da[None] * t, axis=1) + dc
            ds2 = np.sum(
                -2 * w * t * (1 - t * t) * h * h + 2 * da[None] * (1 - t * t) * h,
                axis=1,
            )
            ds = np.sum(w * delta + da[None] * t + da[None] * delta, axis=1) + dc
            tail = np.sum(w * two + da[None] * one, axis=1)
            nonlinear_increment = ds2 / 2 + tail
            r = np.mean(
                centered_remainder(self.s, ds)
                + (self.p0 - self.y)[:, None] * tail
                + self.p0[:, None]
                * (1 - self.p0[:, None])
                * nonlinear_increment
                * (2 * ds1 + nonlinear_increment)
                / 2,
                axis=0,
            )
            analytic_q = (
                np.mean(
                    (self.p0 - self.y)[:, None] * ds2
                    + self.p0[:, None] * (1 - self.p0[:, None]) * ds1**2,
                    axis=0,
                )
                / 2
                + penalty_q
            )
        # Retain saved H, including its numerical discrepancy from analytical H.
        r += analytic_q - q
        error = np.divide(np.abs(r), q, out=np.zeros_like(q), where=q > 0)
        if np.any(~np.isfinite(error)) or np.any(q < 0):
            raise ValueError("Nonfinite error or negative quadratic energy")
        return {
            "relative": error,
            "error": error > 0.1,
            "out": 2 * q > 1,
            "joint": (error > 0.1) | (2 * q > 1),
            "q": q,
            "quadratic_relative_discrepancy": np.divide(
                np.abs(analytic_q - q), q, out=np.zeros_like(q), where=q > 0
            ),
        }
