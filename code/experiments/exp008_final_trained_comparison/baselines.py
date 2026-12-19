"""Original-project finite differences:100 sphere directions, two steps, strict max."""

import time

import numpy as np
from scipy.linalg import eigvalsh, qr
from scipy.special import expit


def affine_difference(evaluator, direction, step, factor):
    p = expit(evaluator.s + step * (evaluator.design @ direction))
    weight = p * (1 - p) - evaluator.p0 * (1 - evaluator.p0)
    matrix = (factor * weight) @ factor.T / len(p)
    return float(max(abs(eigvalsh(matrix, check_finite=False)))) / step


def restricted_hessian_function(evaluator):
    """Exact restricted full-MLP Hessian via10-dimensional autodiff HVPs."""
    import torch
    import torch.nn.functional as F

    dtype = torch.float64
    hidden = torch.tensor(evaluator.hidden, dtype=dtype)
    head = torch.tensor(evaluator.head, dtype=dtype)
    bias = torch.tensor(evaluator.bias, dtype=dtype)
    a = torch.tensor(evaluator.a, dtype=dtype)
    w = torch.tensor(evaluator.p["head.weight"][0], dtype=dtype)
    b = torch.tensor(evaluator.p["head.bias"][0], dtype=dtype)
    y = torch.tensor(evaluator.y, dtype=dtype)
    gram = torch.tensor(evaluator.basis_gram, dtype=dtype)

    def loss(z):
        logits = torch.tanh(a + hidden @ z) @ (w + head @ z) + b + bias @ z
        return (
            F.binary_cross_entropy_with_logits(logits, y)
            + evaluator.l2 * (z @ gram @ z) / 2
        )

    def hessian(z):
        t = torch.tensor(z, dtype=dtype, requires_grad=True)
        g = torch.autograd.grad(loss(t), t, create_graph=True)[0]
        columns = [
            torch.autograd.grad(g[j], t, retain_graph=j + 1 < len(t))[0]
            for j in range(len(t))
        ]
        return torch.stack(columns).detach().numpy()

    return hessian


def practical(evaluator, rng, count=100, steps=(1e-4, 5e-4)):
    started = time.perf_counter()
    d = evaluator.H.shape[0]
    directions = rng.standard_normal((count, d))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    values = []
    if evaluator.mode != "full_mlp":
        # Thin QR preserves all nonzero eigenvalues of X' diag(delta) X,
        # while avoiding200 dense785x785 eigendecompositions.
        _, factor = qr(evaluator.design.T, mode="economic", check_finite=False)
        for direction in directions:
            values.append(
                [affine_difference(evaluator, direction, t, factor) for t in steps]
            )
    else:
        hessian = restricted_hessian_function(evaluator)
        h0 = hessian(np.zeros(d))
        for direction in directions:
            values.append(
                [
                    float(max(abs(eigvalsh(hessian(t * direction) - h0)))) / t
                    for t in steps
                ]
            )
    values = np.asarray(values)
    return {
        "directions": directions,
        "steps": np.asarray(steps),
        "estimates": values,
        "L_H": np.asarray(values.max()),
        "seconds": np.asarray(time.perf_counter() - started),
    }


def analytical_bound(evaluator, legacy):
    """Established norm-product envelopes, now evaluated on exact saved data."""
    if evaluator.mode != "full_mlp":
        value = np.mean(np.linalg.norm(evaluator.design, axis=1) ** 3) / (
            6 * np.sqrt(3)
        )
        return min(value, legacy), "analytical mean augmented-feature norm cubed"
    r = 1 / np.sqrt(np.linalg.eigvalsh(evaluator.H)[-1])
    h = np.linalg.norm(evaluator.hidden, axis=-1)
    da = np.linalg.norm(evaluator.head, axis=-1)
    db = np.linalg.norm(evaluator.bias)
    a = np.abs(evaluator.p["head.weight"][0]) + r * da
    s1 = (a * h + da).sum(axis=1) + db
    s2 = (a * h * h + 2 * da * h).sum(axis=1)
    s3 = (2 * a * h**3 + 3 * da * h * h).sum(axis=1)
    value = np.mean(0.1 * s1**3 + 0.75 * s1 * s2 + s3)
    return min(
        value, legacy
    ), "physical uniform norm-product bound on matched-locality ball"
