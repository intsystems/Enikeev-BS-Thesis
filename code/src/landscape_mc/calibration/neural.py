"""Joint-locality neural calibration built on M5 scalar certificates.

No work is performed on import. Probe values are presumed exact real directional
quantities for mathematical statements; ordinary float64 is not interval arithmetic.
"""

import numpy as np
from scipy.stats import chi2

from landscape_mc.calibration import (
    binomial_ucb,
    bounded_ucb,
    conditional_moment_bound,
    directional_radius,
    moment_bound,
    radius_probability,
)

METHODS = (
    "euclidean",
    "m2",
    "m2_radius",
    "moment",
    "conditional",
    "angular_uniform",
    "angular_directional",
    "empirical",
)


def independent_streams(seed, n_calibration, n_validation, d):
    """Disjoint SeedSequence children; CRN only within a named stream."""
    children = np.random.SeedSequence(seed).spawn(3)
    angular = np.random.default_rng(children[0])
    calibration = np.random.default_rng(children[1]).standard_normal((n_calibration, d))
    validation = np.random.default_rng(children[2]).standard_normal((n_validation, d))
    return angular, calibration, validation


def _numpy_samples(value):
    """Normalize optional Torch tensors without importing Torch for NumPy users."""
    # Torch exposes all three methods; detach avoids autograd/NumPy dispatch,
    # cpu makes CUDA inputs explicit. np.asarray preserves existing arrays.
    if all(hasattr(value, name) for name in ("detach", "cpu", "numpy")):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def joint_events(signed_relative, points, psi, r0):
    signed_relative = _numpy_samples(signed_relative)
    points = _numpy_samples(points)
    if points.ndim < 1:
        raise ValueError("incompatible samples: points need a coordinate axis")
    if (
        np.any(~np.isfinite(points))
        or not np.isfinite(psi)
        or psi <= 0
        or not np.isfinite(r0)
        or r0 <= 0
    ):
        raise ValueError(
            "finite samples, positive tolerance and finite trusted radius required"
        )
    error = np.abs(signed_relative) > psi
    outside = np.sum(points**2, axis=-1) > r0 * r0
    if error.shape != outside.shape or np.any(~np.isfinite(signed_relative)):
        raise ValueError(
            "nonfinite residual or incompatible samples; no certificate can be issued"
        )
    return {"error": error, "out": outside, "joint": error | outside}


def probability_metrics(events, alpha):
    n = len(events["joint"])
    if n < 1:
        raise ValueError("positive validation budget required")
    result = {}
    for key in ["error", "out", "joint"]:
        k = int(np.sum(events[key]))
        result[f"p_{key}"] = k / n
        result[f"p_{key}_ucb"] = binomial_ucb(k, n, alpha / 3)
        result[f"count_{key}"] = k
    return result


def ct_upper(third, d, m3_origin, alpha, simultaneous=1):
    """Bounded-probe UCB; never silently pass a raw Ct estimate as certified."""
    if m3_origin < 0 or not np.isfinite(m3_origin):
        raise ValueError("known finite M3 at origin required")
    third = np.asarray(third, dtype=float)
    if np.any(~np.isfinite(third)):
        raise ValueError("nonfinite directional derivative")
    estimate = d * np.mean(third**2) / 9
    bound = d * m3_origin**2 / 9
    if bound == 0:
        if np.any(third != 0):
            raise ValueError(
                "zero analytic cubic bound disagrees with computed derivative"
            )
        return 0.0, 0.0
    observations = third**2 / m3_origin**2
    if np.any(observations > 1 + 1e-10):
        raise ValueError("analytic cubic bound violated numerically; stop and inspect")
    upper = bound * bounded_ucb(
        np.minimum(observations, 1),
        alpha,
        simultaneous=simultaneous,
        method="bernstein",
    )
    return float(estimate), float(upper)


def angular_bounds(third, k4, d, psi, r0, scales, alpha, simultaneous):
    radii = directional_radius(np.abs(third) / 3, np.asarray(k4) / 12, psi, r0)
    return np.array(
        [
            bounded_ucb(
                radius_probability(radii, s, d),
                alpha,
                simultaneous=simultaneous,
                method="bernstein",
            )
            for s in scales
        ]
    )


def grid_curves(
    *,
    d,
    psi,
    r0,
    scales,
    third,
    k4_directional,
    k4_uniform,
    m3_uniform,
    m3_by_radius,
    ct_bound,
    empirical_joint,
    alpha_angular,
    alpha_empirical,
    simultaneous_angular,
    simultaneous_empirical,
    euclidean_radius=None,
    methods=METHODS,
):
    """All methods target the same JOINT event on the same sampling family.

    m3_by_radius contains deterministic (radius, uniform M3(radius)) pairs;
    their smallest valid upper bound may be taken without statistical penalty.
    Every supplied third/K4/radius map must be fixed before angular sampling
    or justified as a globally valid analytic map (not a fitted maximum).
    """
    scales = np.asarray(scales, dtype=float)
    if scales.ndim != 1 or len(scales) == 0 or np.any(scales <= 0):
        raise ValueError("a prespecified positive finite scale grid is required")
    if not np.all(np.isfinite(scales)):
        raise ValueError("finite scale grid required")
    if np.any(np.asarray(k4_directional) > k4_uniform * (1 + 1e-10) + 1e-14):
        raise ValueError(
            "directional envelope exceeds analytic uniform envelope; inspect inputs"
        )
    bounds = {}
    if "euclidean" in methods and euclidean_radius is not None:
        bounds["euclidean"] = np.array(
            [radius_probability(min(r0, euclidean_radius), s, d) for s in scales]
        )
    if "m2" in methods:
        radius = min(r0, 3 * psi / m3_uniform) if m3_uniform > 0 else r0
        bounds["m2"] = np.array([radius_probability(radius, s, d) for s in scales])
    if "m2_radius" in methods:
        radii = [
            min(r0, radius, 3 * psi / m3) if m3 > 0 else min(r0, radius)
            for radius, m3 in m3_by_radius
        ]
        sufficient = max(radii)
        bounds["m2_radius"] = np.array(
            [radius_probability(sufficient, s, d) for s in scales]
        )
    if "moment" in methods:
        radii = np.geomspace(max(r0 * 1e-8, np.finfo(float).tiny), r0, 128)
        valid = radii[k4_uniform * radii * radii / 12 < psi]
        bounds["moment"] = np.array(
            [
                min(
                    (
                        moment_bound(
                            s, d, psi, ct_bound, k4_uniform, r, truncated=False
                        )
                        for r in valid
                    ),
                    default=1.0,
                )
                for s in scales
            ]
        )
    if "conditional" in methods:
        bounds["conditional"] = np.array(
            [
                conditional_moment_bound(s, d, psi, ct_bound, k4_uniform, r0)
                for s in scales
            ]
        )
    if "angular_uniform" in methods:
        bounds["angular_uniform"] = angular_bounds(
            third, k4_uniform, d, psi, r0, scales, alpha_angular, simultaneous_angular
        )
    if "angular_directional" in methods:
        bounds["angular_directional"] = angular_bounds(
            third,
            k4_directional,
            d,
            psi,
            r0,
            scales,
            alpha_angular,
            simultaneous_angular,
        )
    if "empirical" in methods:
        bounds["empirical"] = np.array(
            [
                binomial_ucb(
                    int(np.sum(row)), len(row), alpha_empirical / simultaneous_empirical
                )
                for row in empirical_joint
            ]
        )
    return bounds


def select_scale(scales, bounds, epsilon):
    """No monotonicity assumption on actual failure. Empty acceptance is valid."""
    accepted = np.asarray(scales)[np.asarray(bounds) <= epsilon]
    return float(np.max(accepted)) if len(accepted) else 0.0


def locality_scale(d, r0, epsilon):
    """Exact JOINT-criterion upper cap: required locality alone imposes this."""
    return r0 / np.sqrt(chi2.isf(epsilon, d))


def streaming_probability_metrics(chunks, psi, r0, alpha):
    """Consume (signed_relative_chunk, points_chunk) without retaining samples.

    This is useful for independent validation when per-probe CRN residuals need
    not be cached for several tolerances. Confidence splitting matches the
    batch procedure. Callers supply an independent stream, not training data.
    """
    counts = {"error": 0, "out": 0, "joint": 0}
    n = 0
    for relative, points in chunks:
        events = joint_events(relative, points, psi, r0)
        n += len(events["joint"])
        for name in counts:
            counts[name] += int(np.sum(events[name]))
    if n < 1:
        raise ValueError("empty validation stream")
    result = {}
    for name, count in counts.items():
        result[f"p_{name}"] = count / n
        result[f"p_{name}_ucb"] = binomial_ucb(count, n, alpha / 3)
        result[f"count_{name}"] = count
    return result
