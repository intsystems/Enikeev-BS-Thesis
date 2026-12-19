"""Numerical fixed-subspace geometry for an explicitly supplied scalar objective.

This optional module requires Torch. It never trains a model, changes model
parameters, damps a Hessian, or constructs dense higher derivative tensors.
An objective may provide ``loss_terms(flat)`` yielding already weighted scalar
terms whose sum is EXACTLY ``objective(flat)``. Terms are differentiated and
released one at a time; include regularization exactly once in that iterable.

All verification here is numerical, not a certified spectral enclosure. In
particular a supplied analytic Hessian is trusted to describe the objective.
"""

from collections.abc import Callable, Iterator

import numpy as np
import torch
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh


class GeometryError(RuntimeError):
    """Reject an unsupported or insufficiently accurate numerical geometry."""

    def __init__(self, message, diagnostics=None):
        super().__init__(message)
        self.diagnostics = {} if diagnostics is None else diagnostics


def _reference(reference):
    if not isinstance(reference, torch.Tensor):
        raise TypeError("reference must be a Torch tensor")
    if reference.ndim != 1 or reference.numel() == 0:
        raise ValueError("reference must be a nonempty flat vector")
    if reference.dtype != torch.float64:
        raise ValueError("mathematical geometry requires float64")
    if not bool(torch.isfinite(reference).all()):
        raise ValueError("reference must be finite")


def _direction(reference, vector):
    if not isinstance(vector, torch.Tensor):
        raise TypeError("direction must be a Torch tensor")
    if vector.shape != reference.shape or vector.dtype != reference.dtype:
        raise ValueError("direction shape and dtype must match the reference")
    if vector.device != reference.device or not bool(torch.isfinite(vector).all()):
        raise ValueError("direction must be finite and on the reference device")


def _loss_terms(objective, flat, counters=None) -> Iterator[torch.Tensor]:
    factory = getattr(objective, "loss_terms", None)
    terms = factory(flat) if callable(factory) else iter((objective(flat),))
    seen = False
    for term in terms:
        seen = True
        if not isinstance(term, torch.Tensor) or term.ndim != 0:
            raise ValueError("each objective term must be a scalar Torch tensor")
        if term.dtype != flat.dtype or term.device != flat.device:
            raise ValueError("objective terms must preserve reference dtype and device")
        if not bool(torch.isfinite(term.detach())):
            raise GeometryError("nonfinite objective term at the reference")
        if counters is not None:
            counters["scalar_term_evaluations"] += 1
        yield term
    if not seen:
        raise ValueError("loss_terms must contain at least one scalar term")


def _hvp(objective, reference, vector, counters=None):
    flat = reference.detach().clone().requires_grad_(True)
    direction = vector.detach()
    result = torch.zeros_like(flat)
    if counters is not None:
        counters["hvp_calls"] += 1
        counters["objective_passes"] += 1
    for term in _loss_terms(objective, flat, counters):
        if not term.requires_grad:
            continue
        gradient = torch.autograd.grad(
            term, flat, create_graph=True, allow_unused=True
        )[0]
        if gradient is None or not gradient.requires_grad:
            continue
        projection = torch.dot(gradient, direction)
        second = torch.autograd.grad(projection, flat, allow_unused=True)[0]
        if second is not None:
            result.add_(second.detach())
        del gradient, projection, second
    if not bool(torch.isfinite(result).all()):
        raise GeometryError("nonfinite Hessian-vector product")
    return result.detach()


def hvp(objective: Callable, reference: torch.Tensor, vector: torch.Tensor):
    """Return the exact-autodiff Hessian product, up to float64 arithmetic.

    The objective and caller's tensors/gradients are not mutated. A streamed
    ``loss_terms`` protocol differentiates each exact weighted term once.
    Constant and linear terms contribute zero without forcing graph creation.
    """
    _reference(reference)
    _direction(reference, vector)
    with torch.enable_grad():
        return _hvp(objective, reference, vector)


def directional_derivative(objective, reference, direction, order=3):
    """Return D^order f(reference)[direction^order] without factorials.

    Differentiate a scalar ray parameter repeatedly. Once a polynomial graph
    becomes constant its further derivatives are zero. Streamed terms share
    only the ray graph; retaining that tiny path avoids reusing a freed graph.
    Returned output is detached and does not support further differentiation.
    """
    _reference(reference)
    _direction(reference, direction)
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError("order must be a positive integer")
    with torch.enable_grad():
        t = torch.zeros((), dtype=reference.dtype, device=reference.device)
        t.requires_grad_(True)
        flat = reference.detach() + t * direction.detach()
        total = torch.zeros_like(t)
        for term in _loss_terms(objective, flat):
            value = term
            derivative = None
            for degree in range(order):
                if not value.requires_grad:
                    value = torch.zeros_like(t)
                    break
                derivative = torch.autograd.grad(
                    value,
                    t,
                    create_graph=degree + 1 < order,
                    retain_graph=True,
                    allow_unused=True,
                )[0]
                if derivative is None:
                    value = torch.zeros_like(t)
                    break
                value = derivative
            total.add_(value.detach())
            del value, term, derivative
        if not bool(torch.isfinite(total)):
            raise GeometryError("nonfinite directional derivative")
        return total.detach()


def _inverse_sqrt(projected, *, positive_tol=0.0, symmetry_tol=1e-10):
    if projected.ndim != 2 or projected.shape[0] != projected.shape[1]:
        raise ValueError("projected Hessian must be square")
    if projected.shape[0] == 0 or projected.dtype != torch.float64:
        raise ValueError("nonempty float64 projected Hessian required")
    if not bool(torch.isfinite(projected).all()):
        raise GeometryError("projected Hessian contains nonfinite entries")
    norm = torch.linalg.vector_norm(projected)
    floor = torch.finfo(projected.dtype).tiny
    symmetry = torch.linalg.vector_norm(projected - projected.T) / norm.clamp_min(floor)
    if float(symmetry) > symmetry_tol:
        raise GeometryError("projected Hessian is not numerically symmetric")
    symmetric = (projected + projected.T) / 2
    eigenvalues, eigenvectors = torch.linalg.eigh(symmetric)
    if bool((eigenvalues <= positive_tol).any()):
        raise GeometryError("projected Hessian is not strictly positive definite")
    return (eigenvectors / torch.sqrt(eigenvalues)) @ eigenvectors.T


def whitened_transform(projected, basis):
    """Return A=U(U^T H U)^(-1/2), requiring an undamped SPD restriction.

    The caller supplies the actual projected Hessian and a fixed basis. No
    ambient eigenvector assumption is required for the identity A^T H A=I.
    """
    if not isinstance(basis, torch.Tensor) or not isinstance(projected, torch.Tensor):
        raise TypeError("basis and projected Hessian must be Torch tensors")
    if basis.ndim != 2 or projected.ndim != 2 or basis.shape[1] != projected.shape[0]:
        raise ValueError("incompatible basis and projected Hessian shapes")
    if basis.dtype != torch.float64 or basis.device != projected.device:
        raise ValueError("basis and projected Hessian must share float64 device")
    if not bool(torch.isfinite(basis).all()):
        raise ValueError("basis must be finite")
    return (basis @ _inverse_sqrt(projected)).detach()


def build_geometry(
    objective,
    reference,
    dimension,
    *,
    exact=False,
    positive_tol=1e-8,
    eig_tol=1e-7,
    residual_tol=1e-5,
    seed=42,
    maxiter=300,
    dense_limit=1024,
    supplied_hessian=None,
):
    """Construct a fixed numerical SPD restriction and whitening transform.

    ``dimension=None`` requests ALL parameters and requires ``exact=True``.
    Dense work is limited to ``dense_limit`` parameters. A supplied analytic
    Hessian avoids dense autodiff construction and is explicitly trusted.
    Otherwise exact dense work uses streamed HVP columns. Matrix-free work
    uses ARPACK's largest-algebraic eigenvectors through a CPU LinearOperator;
    each product runs on the reference device and copies its result to CPU.

    Every candidate basis is QR-normalized, reprojected, and Ritz-rotated.
    Insufficient positive curvature, nonconvergence, or excessive numerical
    residuals cause GeometryError; there is no eigenvalue clamp or damping.
    Counters include subsequent projection checks but exclude caller setup.
    """
    _reference(reference)
    p = reference.numel()
    for name, value in (("maxiter", maxiter), ("dense_limit", dense_limit)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in (
        ("positive_tol", positive_tol),
        ("eig_tol", eig_tol),
        ("residual_tol", residual_tol),
    ):
        if (
            not np.isfinite(value)
            or value < 0
            or (name != "positive_tol" and value == 0)
        ):
            raise ValueError(f"invalid {name}")
    if dimension is None:
        if not exact:
            raise ValueError("dimension=None requires explicit exact=True")
        dimension = p
    if isinstance(dimension, bool) or not isinstance(dimension, int):
        raise TypeError("dimension must be an integer or None")
    if not 1 <= dimension <= p:
        raise ValueError("dimension must lie between one and parameter count")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be an explicit nonnegative integer")
    if exact and p > dense_limit:
        raise GeometryError("dense geometry exceeds the explicit parameter limit")
    if not exact and dimension == p:
        raise ValueError("a full-dimensional restriction requires exact=True")
    if supplied_hessian is not None and not exact:
        raise ValueError("supplied_hessian is only supported with exact=True")

    counters = {"hvp_calls": 0, "objective_passes": 0, "scalar_term_evaluations": 0}
    diagnostics = {
        "parameter_count": p,
        "dimension": dimension,
        "seed": seed,
        "positive_tol": positive_tol,
        "eig_tol": eig_tol,
        "residual_tol": residual_tol,
        "dense_hessian_constructed": exact and supplied_hessian is None,
        "dense_hessian_used": bool(exact),
        "hessian_source": "supplied_analytic"
        if supplied_hessian is not None
        else "autodiff",
        "cpu_gpu_transfer_per_arpack_hvp": reference.device.type != "cpu" and not exact,
    }

    def apply(vector):
        with torch.enable_grad():
            return _hvp(objective, reference, vector, counters)

    dense = None
    if exact:
        if supplied_hessian is not None:
            if not isinstance(supplied_hessian, torch.Tensor):
                raise TypeError("supplied_hessian must be a Torch tensor")
            if (
                supplied_hessian.shape != (p, p)
                or supplied_hessian.dtype != torch.float64
            ):
                raise ValueError("supplied_hessian must be a float64 p by p tensor")
            dense = supplied_hessian.detach().to(device=reference.device).clone()
        else:
            identity = torch.eye(p, dtype=reference.dtype, device=reference.device)
            dense = torch.stack([apply(identity[:, j]) for j in range(p)], dim=1)
        if not bool(torch.isfinite(dense).all()):
            raise GeometryError("dense Hessian contains nonfinite entries", diagnostics)
        denominator = torch.linalg.vector_norm(dense).clamp_min(
            torch.finfo(dense.dtype).tiny
        )
        symmetry_error = float(torch.linalg.vector_norm(dense - dense.T) / denominator)
        diagnostics["hessian_symmetry_error"] = symmetry_error
        if symmetry_error > eig_tol:
            raise GeometryError(
                "Hessian symmetry residual exceeds tolerance", diagnostics
            )
        dense = (dense + dense.T) / 2
        _, vectors = torch.linalg.eigh(dense)
        candidate = vectors[:, -dimension:].flip(dims=(1,))
    else:
        rng = np.random.default_rng(seed)
        initial = rng.standard_normal(p)
        initial /= np.linalg.norm(initial)

        def matvec(vector):
            vector = np.asarray(vector, dtype=np.float64).reshape(p)
            direction = torch.as_tensor(
                vector, dtype=reference.dtype, device=reference.device
            )
            return apply(direction).cpu().numpy()

        operator = LinearOperator((p, p), matvec=matvec, dtype=np.float64)
        try:
            _, vectors = eigsh(
                operator,
                k=dimension,
                which="LA",
                tol=eig_tol,
                maxiter=maxiter,
                v0=initial,
            )
        except ArpackNoConvergence as error:
            diagnostics["arpack_converged"] = False
            diagnostics["counters"] = counters.copy()
            raise GeometryError(
                "ARPACK did not converge; geometry rejected", diagnostics
            ) from error
        diagnostics["arpack_converged"] = True
        candidate = torch.as_tensor(
            vectors.copy(), dtype=reference.dtype, device=reference.device
        )

    basis, _ = torch.linalg.qr(candidate, mode="reduced")
    h_basis = (
        dense @ basis
        if dense is not None
        else torch.stack([apply(basis[:, j]) for j in range(dimension)], dim=1)
    )
    projected = basis.T @ h_basis
    projection_norm = torch.linalg.vector_norm(projected).clamp_min(
        torch.finfo(projected.dtype).tiny
    )
    projection_asymmetry = float(
        torch.linalg.vector_norm(projected - projected.T) / projection_norm
    )
    diagnostics["projection_symmetry_error"] = projection_asymmetry
    if projection_asymmetry > eig_tol:
        raise GeometryError(
            "projected Hessian symmetry residual exceeds tolerance", diagnostics
        )
    projected = (projected + projected.T) / 2
    eigenvalues, rotation = torch.linalg.eigh(projected)
    eigenvalues, rotation = eigenvalues.flip(dims=(0,)), rotation.flip(dims=(1,))
    if bool((eigenvalues <= positive_tol).any()):
        diagnostics["minimum_ritz_eigenvalue"] = float(eigenvalues.min())
        diagnostics["counters"] = counters.copy()
        raise GeometryError(
            "insufficient positive curvature; no damping applied", diagnostics
        )
    basis = basis @ rotation
    h_basis = h_basis @ rotation
    projected = rotation.T @ projected @ rotation
    projected = (projected + projected.T) / 2
    absolute_residuals = torch.linalg.vector_norm(h_basis - basis * eigenvalues, dim=0)
    residual_denominator = torch.maximum(
        torch.linalg.vector_norm(h_basis, dim=0), torch.abs(eigenvalues)
    ).clamp_min(torch.finfo(reference.dtype).tiny)
    residuals = absolute_residuals / residual_denominator
    identity = torch.eye(dimension, dtype=reference.dtype, device=reference.device)
    orthogonality_error = float(torch.linalg.vector_norm(basis.T @ basis - identity))
    inverse_root = _inverse_sqrt(
        projected, positive_tol=positive_tol, symmetry_tol=eig_tol
    )
    transform = basis @ inverse_root
    whiten_error = float(
        torch.linalg.vector_norm(inverse_root @ projected @ inverse_root - identity)
    )
    diagnostics.update(
        maximum_relative_residual=float(residuals.max()),
        maximum_absolute_residual=float(absolute_residuals.max()),
        orthogonality_error=orthogonality_error,
        whiten_error=whiten_error,
        minimum_ritz_eigenvalue=float(eigenvalues.min()),
        residual_operator="supplied_hessian"
        if supplied_hessian is not None
        else "autodiff_hvp",
        positive_eigenvalues_modified=False,
    )
    if (
        not bool(torch.isfinite(residuals).all())
        or float(residuals.max()) > residual_tol
    ):
        diagnostics["counters"] = counters.copy()
        raise GeometryError(
            "eigenpair residual exceeds tolerance; geometry rejected", diagnostics
        )
    if orthogonality_error > residual_tol or whiten_error > residual_tol:
        raise GeometryError(
            "basis or whitening residual exceeds tolerance", diagnostics
        )
    return {
        "basis": basis.detach(),
        "projected": projected.detach(),
        "transform": transform.detach(),
        "eigenvalues": eigenvalues.detach(),
        "residuals": residuals.detach(),
        "absolute_residuals": absolute_residuals.detach(),
        "diagnostics": diagnostics,
        "counters": counters,
    }
