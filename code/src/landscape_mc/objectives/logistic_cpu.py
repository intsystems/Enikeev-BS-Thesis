"""CPU affine-logit derivatives and stable relative Taylor remainder (float64)."""

import math

import numpy as np
from scipy.special import expit

from landscape_mc.objectives.interval_envelopes import LOGISTIC, _critical_points

C3 = 1 / (6 * np.sqrt(3))


def objective(w, x, y, lam):
    s = x @ w
    p = expit(s)
    return (
        np.mean(np.logaddexp(0, s) - y * s) + lam * (w @ w) / 2,
        x.T @ (p - y) / len(y) + lam * w,
    )


def hessian(w, x, lam):
    p = expit(x @ w)
    return x.T @ ((p * (1 - p))[:, None] * x) / len(x) + lam * np.eye(x.shape[1])


def lipschitz(x):
    """Triangle/operator norm bound on the Hessian difference, globally valid."""
    return C3 * np.mean(np.linalg.norm(x, axis=1) ** 3)


def fourth_interval(s, projection, left, right):
    """Signed SUM interval as in IntervalNeuralEnvelopes, NumPy CPU variant.

    Endpoints and all polynomial stationary points enclose every logit in the
    closed ray segment. Summing signed intervals retains justified cancellation.
    Nested prefix intervals give a nondecreasing absolute envelope.
    """
    u = expit(s[:, None] + projection * left)
    v = expit(s[:, None] + projection * right)
    lower, upper = np.minimum(u, v), np.maximum(u, v)
    poly = LOGISTIC[4]
    f = lambda z: np.polynomial.polynomial.polyval(z, poly)
    lo, hi = np.minimum(f(u), f(v)), np.maximum(f(u), f(v))
    for c in _critical_points(poly):
        active = (lower <= c) & (c <= upper)
        lo = np.where(active, np.minimum(lo, f(c)), lo)
        hi = np.where(active, np.maximum(hi, f(c)), hi)
    weight = projection**4
    return np.maximum(
        np.abs(np.mean(lo * weight, axis=0)), np.abs(np.mean(hi * weight, axis=0))
    )


def centered_remainder(s, h):
    """Per-example softplus remainder after its quadratic term.

    For |h|<.1 use degree-12 analytic Taylor evaluation to avoid catastrophic
    cancellation. Labels and the quadratic regularizer cancel algebraically.
    Otherwise direct stable softplus differences are well resolved. This is
    ordinary float64 evaluation, not a rigorous arithmetic enclosure.
    """
    p = expit(s)[:, None]
    out = np.logaddexp(0, s[:, None] + h) - np.logaddexp(0, s[:, None])
    out -= p * h + p * (1 - p) * h**2 / 2
    small = np.abs(h) < 0.1
    coeff = np.array([0.0, 1.0])
    terms = []
    for order in range(2, 13):
        derivative = np.polynomial.polynomial.polyder(coeff)
        coeff = np.polynomial.polynomial.polymul(derivative, [0, 1, -1])
        if order >= 3:
            terms.append(
                np.polynomial.polynomial.polyval(p, coeff) / math.factorial(order)
            )
    series = np.zeros_like(h)
    for term in reversed(terms):
        series = series * h + term
    return np.where(small, series * h**3, out)


def events(s, projection, q_unit, sigma, psi=0.1, r0=1.0):
    q = sigma**2 * q_unit
    r = np.mean(centered_remainder(s, sigma * projection), axis=0)
    e = np.divide(np.abs(r), q, out=np.zeros_like(q), where=q > 0)
    return e, e > psi, 2 * q > r0**2
