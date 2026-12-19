"""Signed analytic ray intervals, evaluated in ordinary float64 (no rounding proof)."""

import math
from functools import lru_cache

from landscape_mc.objectives.neural_envelopes import NeuralEnvelopes

# Ascending polynomial coefficients in probability or tanh activation.
LOGISTIC = {2: (0, 1, -1), 3: (0, 1, -3, 2), 4: (0, 1, -7, 12, -6)}
TANH = {
    0: (0, 1),
    1: (1, 0, -1),
    2: (0, -2, 0, 2),
    3: (-2, 0, 8, 0, -6),
    4: (0, 16, 0, -40, 0, 24),
}


@lru_cache(maxsize=32)
def _critical_points(coefficients):
    import numpy as np

    derivative = np.polynomial.polynomial.polyder(coefficients)
    return tuple(
        float(root.real)
        for root in np.polynomial.polynomial.polyroots(derivative)
        if abs(root.imag) < 1e-12
    )


def polynomial_interval(lower, upper, coefficients):
    """Endpoints plus every real critical point; tensors must share a device.

    Critical roots are computed from fixed low-degree polynomials. Floating
    root/evaluation errors are NOT outward rounded. Mathematical enclosure is
    the exact-real construction; numerical evaluations require diagnostics.
    """
    import torch

    def evaluate(x):
        value = torch.zeros_like(x)
        for coefficient in reversed(coefficients):
            value = value * x + coefficient
        return value

    lo = torch.minimum(evaluate(lower), evaluate(upper))
    hi = torch.maximum(evaluate(lower), evaluate(upper))
    for x in _critical_points(tuple(coefficients)):
        active = (lower <= x) & (x <= upper)
        value = evaluate(torch.full_like(lower, x))
        lo = torch.where(active, torch.minimum(lo, value), lo)
        hi = torch.where(active, torch.maximum(hi, value), hi)
    return lo, hi


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def mul(a, b):
    import torch

    values = torch.stack([a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]])
    return values.amin(0), values.amax(0)


def scale(a, x):
    return mul(a, (x, x))


def power(a, order):
    import torch

    if order % 2:
        return a[0] ** order, a[1] ** order
    lo = torch.minimum(a[0] ** order, a[1] ** order)
    lo = torch.where((a[0] <= 0) & (a[1] >= 0), torch.zeros_like(lo), lo)
    return lo, torch.maximum(a[0] ** order, a[1] ** order)


def absolute(a):
    import torch

    return torch.maximum(a[0].abs(), a[1].abs())


class IntervalNeuralEnvelopes(NeuralEnvelopes):
    """Drop-in local envelopes; data and directions are independently chunked.

    Signed sums retain only cancellation justified by interval bounds. Reference
    design caches may be supplied by callers by retaining this object; no model
    evaluation/functional parameter dictionaries are used during trial radii.
    """

    def __init__(self, *args, cache_bytes=64 * 1024**2, **kwargs):
        super().__init__(*args, **kwargs)
        if cache_bytes < 0:
            raise ValueError("nonnegative cache memory budget required")
        self.cache_bytes = int(cache_bytes)
        self._design_cache = {}
        self._cache_used = 0
        self._ray_cache = {}
        self._ray_bytes = 0

    def _cached_design(self, inputs, full):
        key = (inputs.data_ptr(), len(inputs), full)
        if key in self._design_cache:
            return self._design_cache[key]
        value = super()._full_design(inputs) if full else super()._linear_design(inputs)
        size = sum(x.numel() * x.element_size() for x in value)
        if self._cache_used + self._ray_bytes + size <= self.cache_bytes:
            self._design_cache[key] = value
            self._cache_used += size
        return value

    def _linear_design(self, inputs):
        return self._cached_design(inputs, False)

    def _full_design(self, inputs):
        return self._cached_design(inputs, True)

    def clear_ray_cache(self):
        """Caller retains the same direction tensor until this explicit boundary."""
        self._ray_cache.clear()
        self._ray_bytes = 0

    def _ray(self, inputs, directions, design):
        key = (
            inputs.data_ptr(),
            len(inputs),
            directions.data_ptr(),
            tuple(directions.shape),
            tuple(directions.stride()),
            directions._version,
        )
        if key in self._ray_cache:
            return self._ray_cache[key]
        if self.mode != "full_mlp":
            value = (directions @ design.T,)
        else:
            value = (
                self.torch.einsum("nd,bmd->nbm", directions, design),
                directions @ self.blocks["head.weight"][0].T,
                directions @ self.blocks["head.bias"][0],
            )
        size = sum(x.numel() * x.element_size() for x in value)
        if self._cache_used + self._ray_bytes + size <= self.cache_bytes:
            # Retain directions as well, so allocator pointer reuse cannot alias
            # a different tensor before clear_ray_cache().
            self._ray_cache[key] = value
            self._ray_cache[("owner", key)] = directions
            self._ray_bytes += size
        return value

    def interval(self, theta, left, right, local=True, signed=True):
        import torch

        if not (math.isfinite(left) and math.isfinite(right) and 0 <= left <= right):
            raise ValueError("finite ordered nonnegative interval required")
        theta = self._theta(theta)
        result = {
            key: self._zeros(len(theta))
            for key in ("lower3", "upper3", "lower4", "upper4")
        }
        for inputs, targets in self._chunks():
            if self.mode != "full_mlp":
                design, logits = self._linear_design(inputs)
            else:
                design, _ = self._full_design(inputs)
                # Cached reference activation gives preactivation only via the
                # original affine map, avoiding an unstable inverse tanh.
                pre_key = ("pre", inputs.data_ptr(), len(inputs))
                if pre_key not in self._design_cache:
                    pre = (
                        inputs @ self.parameters["hidden.weight"].T
                        + self.parameters["hidden.bias"]
                    )
                    size = pre.numel() * pre.element_size()
                    if self._cache_used + self._ray_bytes + size <= self.cache_bytes:
                        self._design_cache[pre_key] = pre
                        self._cache_used += size
                else:
                    pre = self._design_cache[pre_key]
            for start in range(0, len(theta), self.direction_chunk):
                directions = theta[start : start + self.direction_chunk]
                if self.mode != "full_mlp":
                    (p,) = self._ray(inputs, directions, design)
                    ends = (logits + left * p, logits + right * p)
                    probabilities = (
                        torch.sigmoid(torch.minimum(*ends)),
                        torch.sigmoid(torch.maximum(*ends)),
                    )
                    derivatives = {
                        j: polynomial_interval(*probabilities, LOGISTIC[j])
                        if local
                        else (-torch.ones_like(p) * c, torch.ones_like(p) * c)
                        for j, c in ((3, 0.1), (4, 0.125))
                    }
                    composed = {j: scale(derivatives[j], p**j) for j in (3, 4)}
                else:
                    p, dv, db = self._ray(inputs, directions, design)
                    ends = (pre + left * p, pre + right * p)
                    z = (
                        torch.tanh(torch.minimum(*ends)),
                        torch.tanh(torch.maximum(*ends)),
                    )
                    phi = {j: polynomial_interval(*z, TANH[j]) for j in range(5)}
                    if not local:
                        phi = {
                            j: (-torch.ones_like(p) * c, torch.ones_like(p) * c)
                            for j, c in enumerate((1, 1, 1, 2, 5))
                        }
                    head = self.parameters["head.weight"][0]
                    v = (
                        torch.minimum(head + left * dv, head + right * dv).unsqueeze(1),
                        torch.maximum(head + left * dv, head + right * dv).unsqueeze(1),
                    )
                    ds = {}
                    for j in range(1, 5):
                        term = add(
                            mul(v, scale(phi[j], p**j)),
                            scale(phi[j - 1], j * dv.unsqueeze(1) * p ** (j - 1)),
                        )
                        ds[j] = tuple(x.sum(-1) for x in term)
                    ds[1] = add(ds[1], (db.unsqueeze(1), db.unsqueeze(1)))
                    # Bias may decrease: sum independently bounded bias interval.
                    core = tuple(x.sum(-1) for x in mul(v, phi[0]))
                    bias = (
                        torch.minimum(left * db, right * db).unsqueeze(1),
                        torch.maximum(left * db, right * db).unsqueeze(1),
                    )
                    logits = add(
                        add(core, bias), (self.parameters["head.bias"][0],) * 2
                    )
                    prob = tuple(torch.sigmoid(x) for x in logits)
                    ell = {
                        j: polynomial_interval(*prob, LOGISTIC[j]) for j in (2, 3, 4)
                    }
                    ell[1] = (prob[0] - targets, prob[1] - targets)
                    composed = {
                        3: add(
                            add(
                                mul(ell[3], power(ds[1], 3)),
                                scale(mul(ell[2], mul(ds[1], ds[2])), 3),
                            ),
                            mul(ell[1], ds[3]),
                        )
                    }
                    composed[4] = add(
                        add(
                            add(
                                add(
                                    mul(ell[4], power(ds[1], 4)),
                                    scale(mul(ell[3], mul(power(ds[1], 2), ds[2])), 6),
                                ),
                                scale(mul(ell[2], power(ds[2], 2)), 3),
                            ),
                            scale(mul(ell[2], mul(ds[1], ds[3])), 4),
                        ),
                        mul(ell[1], ds[4]),
                    )
                for j in (3, 4):
                    bounds = (
                        composed[j]
                        if signed
                        else (-absolute(composed[j]), absolute(composed[j]))
                    )
                    for side, value in zip(("lower", "upper"), bounds):
                        result[f"{side}{j}"][start : start + len(directions)] += (
                            value.sum(1)
                        )
        result = {key: value / len(self.inputs) for key, value in result.items()}
        for j in (3, 4):
            result[f"k{j}"] = absolute((result[f"lower{j}"], result[f"upper{j}"]))
        return result

    def directional(self, theta, radius):
        """Intersect independently valid local and legacy global enclosures."""
        import torch

        result = self.interval(theta, 0, radius)
        baseline = super().directional(theta, radius)
        for order in (3, 4):
            bound = baseline[f"k{order}"]
            result[f"lower{order}"] = torch.maximum(result[f"lower{order}"], -bound)
            result[f"upper{order}"] = torch.minimum(result[f"upper{order}"], bound)
            result[f"k{order}"] = absolute(
                (result[f"lower{order}"], result[f"upper{order}"])
            )
        return result
