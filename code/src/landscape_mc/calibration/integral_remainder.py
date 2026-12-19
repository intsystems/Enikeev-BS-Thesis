"""Analytically integrated fixed piecewise fourth-derivative envelopes."""

import numpy as np

from landscape_mc.calibration.radius_dependent import prefix_radius


def piecewise_remainder(t, a, edges, k4):
    """Relative Taylor envelope a*t + integral/(3*t²), with value 0 at t=0.

    edges: (m+1,), k4: (...,m); t,a broadcast to k4 batch shape.
    Each k4[...,j] bounds the whole CLOSED interval, not sampled points.
    The partition and envelope are fixed independently of t. This makes the
    result nondecreasing even when the successive k4 values decrease.
    """
    edges, k4 = np.asarray(edges, dtype=float), np.asarray(k4, dtype=float)
    if (
        edges.ndim != 1
        or len(edges) < 2
        or edges[0] != 0
        or np.any(~np.isfinite(edges))
        or np.any(np.diff(edges) <= 0)
        or k4.ndim < 1
        or k4.shape[-1] != len(edges) - 1
        or np.any(~np.isfinite(k4))
        or np.any(k4 < 0)
    ):
        raise ValueError("invalid fixed partition or interval envelope")
    t, a = np.broadcast_arrays(np.asarray(t, dtype=float), np.asarray(a, dtype=float))
    if (
        np.any(~np.isfinite(t))
        or np.any(t < 0)
        or np.any(t > edges[-1])
        or np.any(~np.isfinite(a))
        or np.any(a < 0)
    ):
        raise ValueError("invalid radius or cubic coefficient")
    # Normalize by t before taking powers; factor x^4-y^4 to avoid subtraction
    # of nearby fourth powers. All factors are nonnegative on clipped cells.
    denominator = np.where(t > 0, t, 1)[..., None]
    left = np.maximum(0, t[..., None] - edges[:-1]) / denominator
    right = np.maximum(0, t[..., None] - edges[1:]) / denominator
    width = np.maximum(0, np.minimum(t[..., None], edges[1:]) - edges[:-1])
    difference = width / denominator
    kernel = difference * (left + right) * (left * left + right * right)
    result = a * t + t * t * np.sum(k4 * kernel, axis=-1) / 12
    return np.where(t == 0, 0.0, result)


def integral_radius(a, edges, k4, psi, *, iterations=70):
    """Sufficient whole-prefix radius, with a fixed unsigned piecewise bound."""
    shape = np.broadcast_shapes(np.shape(a), np.shape(k4)[:-1])
    return prefix_radius(
        lambda t: piecewise_remainder(t, a, edges, k4),
        psi,
        np.full(shape, np.asarray(edges)[-1]),
        iterations=iterations,
    )
