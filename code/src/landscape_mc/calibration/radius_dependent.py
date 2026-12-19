"""Prefix radii from analytically nondecreasing envelopes (float64 evaluation)."""

import numpy as np


def prefix_radius(envelope, psi, r0, *, iterations=70):
    """Batched lower bisection endpoint; caller proves envelope nondecreasing.

    ``envelope(t)`` accepts an array with the shape of ``r0`` and returns
    nonnegative finite values. An endpoint check alone is NOT a certificate
    unless monotonicity (or a whole-prefix majorant) has been established.
    Numerical evaluation here is not outward-rounded interval arithmetic.
    """
    cap = np.asarray(r0, dtype=float)
    if np.any(~np.isfinite(cap)) or np.any(cap < 0):
        raise ValueError("finite nonnegative ray caps required")
    if not np.isfinite(psi) or psi <= 0 or iterations < 1:
        raise ValueError("positive finite tolerance and iteration count required")

    def evaluate(t):
        value = np.broadcast_to(np.asarray(envelope(t), dtype=float), cap.shape)
        if np.any(~np.isfinite(value)) or np.any(value < 0):
            raise ValueError("invalid envelope value")
        return value

    if np.any(evaluate(np.zeros_like(cap)) > psi):
        raise ValueError("envelope must accept the origin")
    accepted_cap = evaluate(cap) <= psi
    lo = np.zeros_like(cap)
    hi = cap.copy()
    for _ in range(iterations):
        mid = lo + (hi - lo) / 2
        valid = evaluate(mid) <= psi
        lo = np.where(valid, mid, lo)
        hi = np.where(valid, hi, mid)
    return np.where(accepted_cap, cap, lo)


def radius_dependent_radius(a, k4_prefix, psi, r0, *, iterations=70):
    """Solve a*t+K4(t)*t²/12 <= psi for a nondecreasing prefix K4.

    k4_prefix must analytically bound every s in [0,t], and be nonnegative
    and nondecreasing. These hypotheses cannot be inferred by finite probing.
    """
    a = np.asarray(a, dtype=float)
    if np.any(~np.isfinite(a)) or np.any(a < 0):
        raise ValueError("finite nonnegative cubic coefficient required")
    cap = np.broadcast_arrays(a, np.asarray(r0, dtype=float))[1]

    def envelope(t):
        k = np.asarray(k4_prefix(t), dtype=float)
        if np.any(~np.isfinite(k)) or np.any(k < 0):
            raise ValueError("finite nonnegative prefix envelope required")
        return a * t + k * t * t / 12

    return prefix_radius(envelope, psi, cap, iterations=iterations)
