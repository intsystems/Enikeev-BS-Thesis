"""Conservative accepted endpoints for proved nondecreasing envelopes."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2


@dataclass(frozen=True)
class ScaleSelection:
    sigma: float
    bound: float
    status: str
    evaluations: int


def continuous_scale(
    bound, epsilon, *, d=None, r0=None, max_scale=1e8, initial=1.0, iterations=100
):
    """Largest accepted lower endpoint within a finite search cap.

    Requires an analytically nondecreasing bound on positive scales. It does
    not apply to actual neural failure probabilities or arbitrary truncated
    moment curves. No infinity is inferred from finite evaluations. A cap
    reached without crossing is explicitly labelled search_cap, not a root.
    """
    if not 0 < epsilon < 1 or not np.isfinite(max_scale) or max_scale <= 0:
        raise ValueError("invalid probability or finite search cap")
    if not np.isfinite(initial) or initial <= 0 or iterations < 1:
        raise ValueError("invalid initial bracket or iteration count")
    cap = float(max_scale)
    locality_limited = False
    if (d is None) != (r0 is None):
        raise ValueError("supply both d and r0 for the exact locality cap")
    if r0 is not None:
        if int(d) != d or d < 1 or np.isnan(r0) or r0 <= 0:
            raise ValueError("invalid locality geometry")
        locality = r0 / np.sqrt(chi2.isf(epsilon, d))
        locality_limited = locality <= cap
        cap = min(cap, locality)
    count = 0

    def evaluate(s):
        nonlocal count
        count += 1
        value = float(bound(s))
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("probability envelope must return finite [0,1] values")
        return value

    zero = evaluate(0.0)
    if zero > epsilon:
        return ScaleSelection(0, zero, "origin_rejected", count)
    lo, lower = 0.0, zero
    hi = min(initial, cap)
    upper = evaluate(hi)
    while upper <= epsilon and hi < cap:
        lo, lower = hi, upper
        hi = min(hi * 2, cap)
        upper = evaluate(hi)
    if upper <= epsilon:
        status = "locality_cap" if locality_limited else "search_cap"
        return ScaleSelection(hi, upper, status, count)
    for _ in range(iterations):
        mid = lo + (hi - lo) / 2
        if mid == lo or mid == hi:
            break
        value = evaluate(mid)
        if value <= epsilon:
            lo, lower = mid, value
        else:
            hi = mid
    return ScaleSelection(
        lo, lower, "accepted_lower_endpoint" if lo else "no_positive_scale", count
    )
