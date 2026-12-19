"""Small dense Gaussian moment formulas for verifying the research notes."""

import numpy as np


def cubic_contractions(tensor):
    """Return the squared Frobenius norm and trace vector of a symmetric cubic."""
    return np.sum(tensor**2), np.einsum("ijj->i", tensor)


def cubic_second_moment(tensor):
    """Return E[T[X, X, X]^2] for a standard Gaussian X."""
    norm_squared, trace = cubic_contractions(tensor)
    return 6 * norm_squared + 9 * (trace @ trace)


def linear_cubic_second_moment(linear, tensor):
    """Return E[(aᵀX)^2 T[X, X, X]^2] for a standard Gaussian X."""
    _, trace = cubic_contractions(tensor)
    contracted_matrix = np.einsum("i,ijk->jk", linear, tensor)
    contracted_vector = contracted_matrix @ linear
    return (
        (linear @ linear) * cubic_second_moment(tensor)
        + 18 * ((linear @ trace) ** 2 + 2 * np.sum(contracted_matrix**2))
        + 36 * (contracted_vector @ trace)
    )


def squared_surrogate_mean(gradient, hessian, covariance, constant=0.0):
    """Return E[(constant + gᵀZ + ZᵀHZ/2)^2] for centered Gaussian Z."""
    product = hessian @ covariance
    trace = np.trace(product)
    return (
        constant**2
        + constant * trace
        + gradient @ covariance @ gradient
        + trace**2 / 4
        + np.trace(product @ product) / 2
    )
