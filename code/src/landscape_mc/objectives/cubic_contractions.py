"""Deterministic cubic identities; float64 results are not rigorous upper bounds."""


def _summary(norm_sq, trace_sq, dimension, **extra):
    import torch

    if not bool(torch.isfinite(norm_sq)) or float(norm_sq) < 0:
        raise ArithmeticError(
            "negative/nonfinite tensor contraction; increase precision"
        )
    return dict(
        ct=(6 * norm_sq + 9 * trace_sq) / (9 * (dimension + 2) * (dimension + 4)),
        tensor_norm_sq=norm_sq,
        trace_norm_sq=trace_sq,
        **extra,
    )


def linear_cubic_moment(envelopes, gram_chunk=128):
    """O(n²d) work, O(nd+chunk*n) storage; never forms ambient cubic tensor.

    Return cancellation ratio as a diagnostic, not a forward-error certificate.
    An inaccurate negative squared norm is rejected, never silently clipped.
    """
    import torch

    if envelopes.mode == "full_mlp" or gram_chunk < 1:
        raise ValueError("linear-logit model and positive Gram chunk required")
    designs, coefficients = [], []
    for inputs, _ in envelopes._chunks():
        b, logits = envelopes._linear_design(inputs)
        p = torch.sigmoid(logits)
        designs.append(b)
        coefficients.append(p * (1 - p) * (1 - 2 * p))
    b, c = torch.cat(designs), torch.cat(coefficients)
    n, d = b.shape
    total, absolute = b.new_zeros(()), b.new_zeros(())
    for start in range(0, n, gram_chunk):
        block = (b[start : start + gram_chunk] @ b.T) ** 3
        terms = block * c[start : start + gram_chunk, None] * c[None, :]
        total += terms.sum()
        absolute += terms.abs().sum()
    v = (c[:, None] * b.square().sum(1, keepdim=True) * b).mean(0)
    return _summary(
        total / n**2,
        v.square().sum(),
        d,
        cancellation_ratio=absolute / total.abs().clamp_min(torch.finfo(b.dtype).tiny),
        numerical_status="deterministic float evaluation, no rounding enclosure",
    )


def restricted_cubic_moment(envelopes, max_dimension=32):
    """Direct chain-rule tensor in restricted coordinates only.

    O(n h d³) arithmetic and O(chunk*d³+chunk*h*d²) working storage;
    reject dimensions over the explicit threshold before tensor construction.
    """
    import torch

    d = envelopes.transform.shape[1]
    if d > max_dimension or max_dimension < 1:
        raise ValueError("restricted tensor dimension exceeds configured threshold")
    total = envelopes.transform.new_zeros((d, d, d))
    for inputs, targets in envelopes._chunks():
        if envelopes.mode != "full_mlp":
            b, logits = envelopes._linear_design(inputs)
            p = torch.sigmoid(logits)
            total += torch.einsum("n,na,nb,nc->abc", p * (1 - p) * (1 - 2 * p), b, b, b)
            continue
        h, z = envelopes._full_design(inputs)
        v = envelopes.parameters["head.weight"][0]
        g = envelopes.blocks["head.weight"][0]
        phi1, phi2, phi3 = 1 - z * z, -2 * z * (1 - z * z), -2 + 8 * z * z - 6 * z**4
        s1 = torch.einsum("m,nm,nma->na", v, phi1, h) + z @ g
        s1 += envelopes.blocks["head.bias"][0]
        s2 = torch.einsum("m,nm,nma,nmb->nab", v, phi2, h, h)
        mixed2 = torch.einsum("ma,nm,nmb->nab", g, phi1, h)
        s2 += mixed2 + mixed2.transpose(1, 2)
        s3 = torch.einsum("m,nm,nma,nmb,nmc->nabc", v, phi3, h, h, h)
        mixed3 = torch.einsum("ma,nm,nmb,nmc->nabc", g, phi2, h, h)
        s3 += mixed3 + mixed3.transpose(1, 2) + mixed3.transpose(1, 3)
        logits = z @ v + envelopes.parameters["head.bias"][0]
        p = torch.sigmoid(logits)
        total += torch.einsum("n,na,nb,nc->abc", p * (1 - p) * (1 - 2 * p), s1, s1, s1)
        cross = torch.einsum("n,na,nbc->abc", p * (1 - p), s1, s2)
        total += cross + cross.transpose(0, 1) + cross.transpose(0, 2)
        total += torch.einsum("n,nabc->abc", p - targets, s3)
    total /= len(envelopes.inputs)
    trace = torch.einsum("ijj->i", total)
    return _summary(
        total.square().sum(),
        trace.square().sum(),
        d,
        tensor=total,
        numerical_status="direct analytic restricted tensor in float arithmetic",
    )
