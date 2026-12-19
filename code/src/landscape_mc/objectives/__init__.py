"""Analytically controlled local polynomial models, not globally positive losses."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Polynomial:
    """Whitened F=q+linear+CP cubic+CP quartic+radial quartic/sixth.

    Unit rows of directions are required. No dense higher-order tensors.
    Fourth derivative bound valid on ||y||<=r0; K6 is global.
    """

    directions: np.ndarray
    cubic: np.ndarray
    quartic: np.ndarray
    radial4: float = 0.0
    radial6: float = 0.0
    r0: float = np.inf
    orthogonal: bool = False

    def __post_init__(self):
        self.directions = np.asarray(self.directions, dtype=float)
        self.cubic = np.asarray(self.cubic, dtype=float)
        self.quartic = np.asarray(self.quartic, dtype=float)
        if (
            self.directions.ndim != 2
            or self.directions.shape[1] < 1
            or self.directions.shape[0] != len(self.cubic)
        ):
            raise ValueError("incompatible CP factors")
        if self.quartic.shape != self.cubic.shape:
            raise ValueError("incompatible quartic factors")
        if any(
            np.any(~np.isfinite(x))
            for x in [
                self.directions,
                self.cubic,
                self.quartic,
                self.radial4,
                self.radial6,
            ]
        ):
            raise ValueError("finite coefficients required")
        if np.isnan(self.r0) or self.r0 <= 0:
            raise ValueError("positive trusted radius required")
        if not np.allclose(np.linalg.norm(self.directions, axis=1), 1):
            raise ValueError("unit CP directions required")
        if self.radial6 != 0 and not np.isfinite(self.r0):
            raise ValueError("finite trusted radius required for sixth-order model")
        if self.orthogonal and not np.allclose(
            self.directions @ self.directions.T, np.eye(len(self.cubic)), atol=1e-12
        ):
            raise ValueError("orthogonality claim is false")

    @property
    def d(self):
        return self.directions.shape[1]

    def derivative3(self, vectors):
        return (np.asarray(vectors) @ self.directions.T) ** 3 @ self.cubic

    def derivative4(self, vectors):
        vectors = np.asarray(vectors)
        return (
            vectors @ self.directions.T
        ) ** 4 @ self.quartic + self.radial4 * np.sum(vectors**2, axis=-1) ** 2

    def remainder(self, y):
        y = np.asarray(y)
        norm2 = np.sum(y * y, axis=-1)
        return (
            self.derivative3(y) / 6
            + self.derivative4(y) / 24
            + self.radial6 * norm2**3 / 720
        )

    def value(self, y):
        y = np.asarray(y)
        # Nonzero gradient, deliberately retained in the Taylor model.
        return y[..., 0] * 0.1 + np.sum(y * y, axis=-1) / 2 + self.remainder(y)

    def relative(self, y):
        norm2 = np.sum(np.asarray(y) ** 2, axis=-1)
        return np.divide(
            self.remainder(y), norm2 / 2, out=np.zeros_like(norm2), where=norm2 > 0
        )

    @property
    def ct(self):
        gram = self.directions @ self.directions.T
        frobenius = self.cubic @ (gram**3) @ self.cubic
        trace_norm = self.cubic @ gram @ self.cubic
        return float(
            (6 * frobenius + 9 * trace_norm) / (9 * (self.d + 2) * (self.d + 4))
        )

    @property
    def a4(self):
        return float(np.sum(self.quartic) + self.radial4 * self.d * (self.d + 2) / 3)

    @property
    def k4(self):
        sixth = abs(self.radial6) * self.r0**2 / 2 if self.radial6 != 0 else 0
        quartic = (
            np.max(np.abs(self.quartic))
            if self.orthogonal
            else np.sum(np.abs(self.quartic))
        )
        return float(quartic + abs(self.radial4) + sixth)

    @property
    def m3(self):
        cubic = (
            np.max(np.abs(self.cubic))
            if self.orthogonal
            else np.sum(np.abs(self.cubic))
        )
        if self.k4 == 0:
            return float(cubic)
        if np.isinf(self.r0):
            return np.inf
        return float(cubic + self.k4 * self.r0)

    def exact_mean_bias(self, sigma):
        return (
            sigma**2 * self.a4 / (4 * self.d)
            + self.radial6 * sigma**4 * (self.d + 2) * (self.d + 4) / 360
        )


def sphere(rng, n, d):
    """Independent uniform unit directions, including signs for d=1."""
    x = rng.standard_normal((n, d))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def family(name, d, strength=1.0, r0=np.inf):
    """Small CP/radial suite, all constants analytically certified."""
    names = {
        "quadratic",
        "rank_one",
        "mixed",
        "distributed",
        "rotated_mixed",
        "quartic",
        "cancel_quartic",
        "sixth",
    }
    if name not in names or d < 1 or int(d) != d:
        raise ValueError("unknown family or invalid dimension")
    if d < 2 and name in {"rotated_mixed", "cancel_quartic"}:
        raise ValueError("this family requires d>=2")
    rows = np.eye(d) if name == "distributed" else np.eye(d)[: min(2, d)]
    c = np.zeros(len(rows))
    k = np.zeros(len(rows))
    radial4 = radial6 = 0.0
    orthogonal = True
    if name in ("rank_one", "mixed"):
        c[0] = strength
    if name == "distributed":
        c[:] = strength / np.sqrt(d)
    if name == "rotated_mixed":
        rows = np.eye(d)[:2].copy()
        rows[1] = (rows[0] + rows[1]) / np.sqrt(2)
        c[:] = [strength, -0.7 * strength]
        orthogonal = False
    if name in ("quartic", "mixed"):
        radial4 = strength * 0.2
    if name == "cancel_quartic":
        k[:] = [strength, -strength]
    if name == "sixth":
        radial6 = strength
    return Polynomial(rows, c, k, radial4, radial6, r0, orthogonal)
