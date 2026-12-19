"""P1 sufficient envelopes; all derivative constants must be supplied validly.

These float64 evaluations are not interval-arithmetic proofs. Statistical bounds
apply only to iid probes with the stated simultaneous error budget.
"""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import hyp1f1
from scipy.stats import beta, chi2


def _problem(d, psi, k4=0.0, ct=0.0, r0=np.inf):
    if int(d) != d or d < 1:
        raise ValueError("d must be a positive integer")
    if not np.isfinite(psi) or psi <= 0:
        raise ValueError("psi must be positive and finite")
    if not np.isfinite(k4) or k4 < 0 or not np.isfinite(ct) or ct < 0:
        raise ValueError("derivative constants must be finite and nonnegative")
    if np.isnan(r0) or r0 <= 0:
        raise ValueError("trusted radius must be positive")


def directional_radius(a, b, psi, r0=np.inf):
    """Stable positive root a*t+b*t²=psi, with broadcastable a,b and radius cap."""
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    if np.any(~np.isfinite(a)) or np.any(a < 0):
        raise ValueError("a must be finite and nonnegative")
    if np.any(~np.isfinite(b)) or np.any(b < 0):
        raise ValueError("b must be finite and nonnegative")
    _problem(1, psi, r0=r0)
    # Scale the denominator before addition; sqrt factors avoid b*psi.
    cross = np.sqrt(b) * np.sqrt(psi)
    scale = np.maximum(a, cross)
    an = np.divide(a, scale, out=np.zeros_like(a), where=scale > 0)
    cn = np.divide(cross, scale, out=np.zeros_like(a), where=scale > 0)
    den = an / 2 + np.hypot(an / 2, cn)
    root = np.full(a.shape, np.inf)
    with np.errstate(over="ignore", divide="ignore", under="ignore"):
        ratio = np.divide(psi, scale, out=np.full_like(a, np.inf), where=scale > 0)
        regular = np.isfinite(ratio) & (den > 0)
        np.divide(ratio, den, out=root, where=regular)
        fallback = ~regular & (scale > 0) & (den > 0)
        alternative = np.divide(psi, den, out=np.full_like(a, np.inf), where=den > 0)
        np.divide(alternative, scale, out=root, where=fallback)
    return np.minimum(r0, root)


def radius_probability(radius, sigma, d):
    """Probability of leaving a ball. sigma=0 means the degenerate origin."""
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative")
    radius = np.asarray(radius, dtype=float)
    if np.any(np.isnan(radius)) or np.any(radius <= 0) or d < 1:
        raise ValueError("positive radii and dimension required")
    if sigma == 0:
        return np.zeros_like(radius)
    with np.errstate(over="ignore"):
        return chi2.sf(np.square(radius / sigma), d)


def moment_bound(sigma, d, psi, ct, k4, radius, truncated=True):
    """Local split bound; caller must ensure radius <= certified R0."""
    _problem(d, psi, k4, ct, radius)
    if sigma == 0:
        return 0.0
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("invalid scale")
    delta = psi if k4 == 0 else psi - k4 * radius**2 / 12
    if delta <= 0:
        return 1.0
    x = (radius / sigma) ** 2
    moment = sigma**2 * ct
    if truncated:
        moment *= chi2.cdf(x, d + 2)
    return min(1.0, chi2.sf(x, d) + moment / delta**2)


def optimized_moment_scale(
    d, psi, epsilon, ct, k4=0.0, r0=np.inf, truncated=True, grid_size=192
):
    """Largest certified scale over a deterministic radial-quantile grid.

    For each u, R=sigma*u. The bound is monotone on its valid interval;
    grid optimization is conservative relative to the continuous optimum.
    """
    _problem(d, psi, k4, ct, r0)
    if not 1e-250 <= epsilon < 1 or grid_size < 2:
        raise ValueError("epsilon must be in [1e-250,1); grid size >=2")
    if ct == 0:
        radius = directional_radius(0.0, k4 / 12, psi, r0)
        return float(radius / np.sqrt(chi2.isf(epsilon, d)))
    tails = np.geomspace(
        max(np.finfo(float).tiny, epsilon * 1e-10), epsilon * (1 - 1e-10), grid_size
    )
    u2 = chi2.isf(tails, d)
    factors = chi2.cdf(u2, d + 2) if truncated else np.ones_like(u2)
    # Solve c*x/(psi-B*x)^2 <= epsilon-tail for x=sigma².
    # Equivalent sqrt(c/(epsilon-tail))*sqrt(x)+B*x <= psi.
    a = np.sqrt(ct * factors / (epsilon - tails))
    radii = directional_radius(a, 0.0, psi) if k4 == 0 else None
    if k4 > 0:
        radii = np.array(
            [
                directional_radius(ai, k4 * ui / 12, psi)
                for ai, ui in zip(a, u2, strict=True)
            ]
        )
    scales = np.minimum(radii, r0 / np.sqrt(u2))
    return float(np.max(scales))


def conditional_moment_bound(sigma, d, psi, ct, k4=0.0, r0=np.inf):
    """Integrate radial conditional Markov with saturation and locality.

    Adaptive quadrature with an upward numerical error allowance; omitted
    far tail is charged as failure. This is not a validated quadrature bound.
    """
    _problem(d, psi, k4, ct, r0)
    if sigma == 0:
        return 0.0
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("invalid scale")
    saturation = float(directional_radius(np.sqrt(ct / d), k4 / 12, psi, r0))
    if np.isinf(saturation):
        return 0.0
    if ct == 0:
        return float(radius_probability(saturation, sigma, d))
    zmax = min((saturation / sigma) ** 2, chi2.isf(1e-13, d))

    def integrand(z):
        t2 = sigma**2 * z
        return chi2.pdf(z, d) * min(1.0, ct * t2 / d / (psi - k4 * t2 / 12) ** 2)

    value, error = quad(integrand, 0, zmax, epsabs=2e-11, epsrel=2e-9)
    return min(1.0, float(value + error + chi2.sf(zmax, d)))


def bounded_ucb(values, alpha, simultaneous=1, method="bernstein"):
    """One-sided iid [0,1] UCB, union-bound over prespecified targets.

    Maurer--Pontil empirical Bernstein (n>=2), or Hoeffding. Do not select
    between inequalities after seeing probes without splitting alpha.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 1 or np.any(~np.isfinite(x)):
        raise ValueError("finite nonempty vector required")
    if np.any((x < 0) | (x > 1)) or not 0 < alpha < 1 or simultaneous < 1:
        raise ValueError("invalid observations or confidence budget")
    if method == "hoeffding":
        margin = np.sqrt(np.log(simultaneous / alpha) / (2 * len(x)))
    elif method == "bernstein" and len(x) >= 2:
        log = np.log(2 * simultaneous / alpha)
        margin = np.sqrt(2 * np.var(x, ddof=1) * log / len(x))
        margin += 7 * log / (3 * (len(x) - 1))
    else:
        raise ValueError("unknown method or insufficient sample size")
    return min(1.0, float(np.mean(x) + margin))


def binomial_ucb(failures, n, alpha):
    """Exact one-sided Clopper--Pearson upper confidence endpoint."""
    if not 0 <= failures <= n or n < 1 or not 0 < alpha < 1:
        raise ValueError("invalid binomial data")
    if failures == n:
        return 1.0
    return float(beta.isf(alpha, failures + 1, n - failures))


def angular_grid_calibration(a, d, psi, epsilon, k4, r0, scales, alpha):
    """Finite prespecified grid: all angular UCBs valid jointly at 1-alpha.

    Scales must be chosen independently of these angular samples. Uses the
    same probes across the grid, which the union bound permits.
    """
    _problem(d, psi, k4, r0=r0)
    scales = np.asarray(scales, dtype=float)
    if scales.ndim != 1 or len(scales) == 0 or np.any(scales <= 0):
        raise ValueError("nonempty positive scale grid required")
    radii = directional_radius(a, k4 / 12, psi, r0)
    bounds = np.array(
        [
            bounded_ucb(radius_probability(radii, s, d), alpha, len(scales))
            for s in scales
        ]
    )
    valid = scales[bounds <= epsilon]
    return (float(np.max(valid)) if len(valid) else 0.0), bounds


def monotone_scale(bound, epsilon, initial=1.0, max_scale=1e8):
    """Safe lower endpoint for a continuous nondecreasing supplied bound.

    Returns inf only for a bound explicitly zero at infinity is NOT inferred:
    if no crossing before max_scale, return max_scale as a finite search cap.
    """
    if not 0 < epsilon < 1 or not 0 < initial <= max_scale:
        raise ValueError("invalid root parameters")
    if bound(0.0) > epsilon:
        return 0.0
    hi = initial
    while bound(hi) <= epsilon and hi < max_scale:
        hi = min(hi * 2, max_scale)
    if bound(hi) <= epsilon:
        return hi
    lo = 0.0
    for _ in range(70):
        mid = (lo + hi) / 2
        if bound(mid) <= epsilon:
            lo = mid
        else:
            hi = mid
    return lo


def mean_bias_bound(sigma, d, a4, k6=0.0):
    """Global C6 directional bound; complete Gaussian mean criterion."""
    _problem(d, 1.0, k4=k6)
    if sigma < 0 or not np.isfinite(sigma) or not np.isfinite(a4):
        raise ValueError("finite scale and contraction required")
    return sigma**2 * abs(a4) / (4 * d) + k6 * sigma**4 * (d + 2) * (d + 4) / 360


def mean_scale(d, psi, a4, k6=0.0):
    """Exact maximum for the sufficient global mean-bias polynomial."""
    _problem(d, psi, k4=k6)
    x = directional_radius(abs(a4) / (4 * d), k6 * (d + 2) * (d + 4) / 360, psi)
    return float(np.sqrt(x))


def rank_one_cubic_probability(sigma, d, psi, strength):
    """Deterministic 1D angular integral, global rank-one cubic only."""
    if strength == 0 or sigma == 0:
        return 0.0
    if d == 1:
        return float(radius_probability(3 * psi / abs(strength), sigma, 1))

    # Theta_1² ~ Beta(1/2,(d-1)/2); integrate via its quantiles.
    def integrand(p):
        w = beta.ppf(p, 0.5, (d - 1) / 2)
        return chi2.sf((3 * psi / (sigma * abs(strength) * w**1.5)) ** 2, d)

    return quad(integrand, 0, 1, epsabs=1e-10, epsrel=1e-8)[0]


def solve_rank_one_scale(d, psi, epsilon, strength):
    if strength == 0:
        return np.inf
    return brentq(
        lambda s: rank_one_cubic_probability(s, d, psi, strength) - epsilon, 1e-12, 1e5
    )


def optimal_truncated_bound(sigma, d, psi, ct, k4=0.0, r0=np.inf):
    """Continuously optimize the valid truncated bound over physical R.

    Unique radius minimum follows from the increasing derivative ratio;
    see M5 proof. Returns (bound, auxiliary radius).
    """
    _problem(d, psi, k4, ct, r0)
    if sigma == 0:
        return 0.0, 0.0
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("invalid scale")
    if ct == 0:
        r = float(directional_radius(0, k4 / 12, psi, r0))
        return float(radius_probability(r, sigma, d)), r
    m, b = ct / d, k4 / 12
    cap = float(directional_radius(np.sqrt(m), b, psi, r0))
    if b == 0:
        return moment_bound(sigma, d, psi, ct, k4, cap), cap

    def derivative_ratio(r):
        if r == 0:
            return -1.0
        delta = psi - b * r * r
        if delta <= 0:
            return 1e200
        z = (r / sigma) ** 2
        # r*S2/f_radial = r^4/(d+2)*1F1(1;(d+4)/2;z/2).
        with np.errstate(over="ignore", invalid="ignore"):
            ratio = r**4 / (d + 2) * hyp1f1(1, (d + 4) / 2, z / 2)
            result = -1 + m * (r / delta) ** 2 + (4 * m * b * ratio / delta) / delta**2
        return min(float(result), 1e200)

    r = (
        cap
        if derivative_ratio(cap) <= 0
        else brentq(
            derivative_ratio,
            0,
            cap,
            xtol=max(np.finfo(float).tiny, cap * 1e-13),
            rtol=1e-13,
            maxiter=300,
        )
    )
    return moment_bound(sigma, d, psi, ct, k4, r), r


def local_mean_bias_bound(sigma, d, a4, k6, r0, tau, b_tau, monotone_envelope=False):
    """Local C6 finite mean bound with certified wider-Gaussian residual L1.

    b_tau bounds E|F(tau X)-P5(tau X)|. If monotone_envelope=True, drop
    the truncated radial CDF; inversion is valid only on sigma²<=R0²/(d+2).
    """
    _problem(d, 1.0, k4=k6, r0=r0)
    if not np.isfinite(tau) or tau <= 0 or not np.isfinite(b_tau) or b_tau < 0:
        raise ValueError(
            "positive finite wider scale and nonnegative residual bound required"
        )
    if not np.isfinite(a4):
        raise ValueError("finite quartic contraction required")
    if sigma == 0:
        return 0.0
    if not 0 < sigma < tau:
        raise ValueError("local mean bound requires 0<sigma<tau")
    if monotone_envelope and sigma > r0 / np.sqrt(d + 2):
        raise ValueError("outside proved monotone inversion range")
    value = sigma**2 * abs(a4) / (4 * d)
    with np.errstate(over="ignore"):
        radial_argument = np.square(np.float64(r0) / sigma)
    factor = 1.0 if monotone_envelope else chi2.cdf(radial_argument, d + 6)
    value += k6 * sigma**4 * (d + 2) * (d + 4) * factor / 360
    if b_tau > 0:
        with np.errstate(over="ignore", under="ignore", divide="ignore"):
            ratio = np.float64(r0) / sigma
            exponent = -0.5 * ratio * ratio * (1 - (sigma / tau) ** 2)
            log_tail = (
                np.log(2.0)
                + np.log(b_tau)
                - np.log(d)
                + d * (np.log(tau) - np.log(sigma))
                + exponent
                - 2 * np.log(sigma)
            )
            value += np.exp(log_tail)
    return float(value)
