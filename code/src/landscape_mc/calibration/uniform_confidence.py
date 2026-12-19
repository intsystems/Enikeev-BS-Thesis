"""Distribution-free simultaneous scale confidence from a fixed IID radius map."""

import numpy as np
from scipy.stats import chi2


def dkw_correction(n, alpha):
    """Two-sided Massart-DKW correction, used for a one-sided conclusion.

    P(sup_x |G_N-G| > delta) <= 2 exp(-2 N delta²).
    Using this two-sided form avoids a silently stronger one-sided constant.
    """
    if int(n) != n or n < 1 or not 0 < alpha < 1:
        raise ValueError("positive sample count and alpha in (0,1) required")
    return min(1.0, float(np.sqrt(np.log(2 / alpha) / (2 * n))))


def radius_survival(radii, sigma, d):
    """Angular contributions, including atoms at zero and infinity."""
    radii = np.asarray(radii, dtype=float)
    if np.any(np.isnan(radii)) or np.any(radii < 0):
        raise ValueError("nonnegative radii (possibly infinity) required")
    if int(d) != d or d < 1 or not np.isfinite(sigma) or sigma < 0:
        raise ValueError("invalid dimension or scale")
    if sigma == 0:
        return np.zeros_like(radii)
    with np.errstate(over="ignore"):
        return chi2.sf((radii / sigma) ** 2, d)


class DKWRadiusBound:
    """Fixed radius sample; a whole positive-scale curve with confidence 1-alpha.

    Each separately configured radius map needs a confidence allocation. The
    same directions may be shared across maps but do not remove multiplicity.
    Float64 chi-square evaluations carry no rigorous rounding guarantee.
    """

    def __init__(self, radii, d, alpha, *, clipped=True):
        radii = np.asarray(radii, dtype=float)
        if radii.ndim != 1 or not len(radii):
            raise ValueError("nonempty radius vector required")
        radius_survival(radii, 1.0, d)
        self.radii = np.sort(radii)
        self.d = d
        self.delta = dkw_correction(len(radii), alpha)
        self.clipped = clipped
        cumulative = np.minimum(1, self.delta + np.arange(len(radii) + 1) / len(radii))
        self.weights = np.diff(cumulative)

    def __call__(self, sigma):
        values = radius_survival(self.radii, sigma, self.d)
        if sigma == 0:
            # Degenerate Y=0 is successful by convention; the positive-scale
            # limit can remain delta or higher when some radii are zero.
            return 0.0
        if self.clipped:
            return min(1.0, float(self.delta + np.dot(self.weights, values)))
        return min(1.0, float(np.mean(values) + self.delta))


def allocate_confidence(alpha, labels):
    """Prespecified equal union allocation; no independence needed."""
    labels = tuple(labels)
    if not 0 < alpha < 1 or not labels or len(set(labels)) != len(labels):
        raise ValueError("unique nonempty labels and alpha in (0,1) required")
    return dict.fromkeys(labels, alpha / len(labels))


def paired_radius_curves(radii, d, alpha, grid, coarse_grid):
    """Reuse a fixed radius vector for DKW and simultaneous Bernstein.

    Bernstein's single family covers both prespecified grids (duplicates are
    conservatively counted). DKW's one event covers both and continuous scales.
    Caller allocates alpha separately to each of these two confidence events.
    No derivative/envelope callback can be invoked by this statistical layer.
    """
    from landscape_mc.calibration import bounded_ucb

    bound = DKWRadiusBound(radii, d, alpha)
    grids = [np.asarray(grid, dtype=float), np.asarray(coarse_grid, dtype=float)]
    if any(
        g.ndim != 1 or len(g) == 0 or np.any(~np.isfinite(g)) or np.any(g <= 0)
        for g in grids
    ):
        raise ValueError("prespecified positive finite scale grids required")
    multiplicity = sum(map(len, grids))
    curves = []
    for g in grids:
        curves.append(
            {
                "dkw": np.asarray([bound(s) for s in g]),
                "bernstein": np.asarray(
                    [
                        bounded_ucb(
                            radius_survival(radii, s, d),
                            alpha,
                            simultaneous=multiplicity,
                        )
                        for s in g
                    ]
                ),
            }
        )
    return bound, curves[0], curves[1]
