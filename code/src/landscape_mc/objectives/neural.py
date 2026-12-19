"""Fixed empirical objective with functional parameters and bounded working data.

No random minibatches, AMP, parameter mutation, or hidden dataset access. Chunk
weights always use the full fixed subset size; regularization occurs exactly once.
"""

import math

import torch
from torch.func import functional_call
from torch.nn import functional

from landscape_mc.models.smooth import explicit_l2


class FlatObjective:
    def __init__(self, model, layout, inputs, targets, l2=1e-4, data_chunk=128):
        if len(inputs) == 0 or len(inputs) != len(targets) or data_chunk < 1:
            raise ValueError(
                "a nonempty fixed subset and positive chunk size are required"
            )
        if not math.isfinite(l2) or l2 < 0 or inputs.ndim != 2 or targets.ndim != 1:
            raise ValueError(
                "finite nonnegative L2, matrix inputs and vector targets required"
            )
        if not bool(torch.isfinite(inputs).all()) or not bool(
            torch.isfinite(targets).all()
        ):
            raise ValueError("finite fixed dataset required")
        if bool(((targets < 0) | (targets > 1)).any()):
            raise ValueError("binary targets must lie in [0,1]")
        self.model, self.layout = model, layout
        self.inputs, self.targets = inputs, targets
        self.l2, self.data_chunk = l2, int(data_chunk)
        self.base_parameters = {
            n: p.detach().clone() for n, p in model.named_parameters()
        }
        self.buffers = {n: p.detach().clone() for n, p in model.named_buffers()}
        self.counters = {
            "loss_points": 0,
            "data_chunks": 0,
            "gradient_calls": 0,
            "hvp_calls": 0,
            "directional_calls": 0,
        }

    def parameters(self, vector):
        return {**self.base_parameters, **self.layout.unpack(vector)}

    def loss_terms(self, vector):
        """Yield fresh graphs per term so HVP/Dk consumers can free each chunk."""
        n = len(self.inputs)
        self.counters["loss_points"] += 1
        for start in range(0, n, self.data_chunk):
            # Rebuild views per chunk: an earlier derivative may free its graph.
            params = self.parameters(vector)
            x = self.inputs[start : start + self.data_chunk].to(
                vector.device, vector.dtype
            )
            y = self.targets[start : start + self.data_chunk].to(
                vector.device, vector.dtype
            )
            logits = functional_call(
                self.model, (params, self.buffers), (x,), strict=True
            )
            self.counters["data_chunks"] += 1
            yield (
                functional.binary_cross_entropy_with_logits(logits, y, reduction="sum")
                / n
            )
        yield explicit_l2(self.parameters(vector).values(), self.l2)

    def __call__(self, vector):
        return sum(self.loss_terms(vector))

    def gradient(self, reference):
        self.counters["gradient_calls"] += 1
        result = torch.zeros_like(reference)
        for start in range(0, len(self.inputs), self.data_chunk):
            vector = reference.detach().requires_grad_(True)
            params = self.parameters(vector)
            x = self.inputs[start : start + self.data_chunk].to(
                vector.device, vector.dtype
            )
            y = self.targets[start : start + self.data_chunk].to(
                vector.device, vector.dtype
            )
            logits = functional_call(
                self.model, (params, self.buffers), (x,), strict=True
            )
            term = functional.binary_cross_entropy_with_logits(
                logits, y, reduction="sum"
            ) / len(self.inputs)
            result += torch.autograd.grad(term, vector)[0].detach()
            self.counters["data_chunks"] += 1
        # All inactive regularizer terms are constant with respect to active vector.
        result += self.l2 * reference
        return result

    def batch_values(self, vectors, perturbation_batch=4):
        """No graphs; vectorized perturbations via functional vmap in small batches."""
        if vectors.ndim == 1:
            vectors = vectors[None]
        if perturbation_batch < 1:
            raise ValueError("positive perturbation batch required")
        values = []
        with torch.no_grad():
            for start in range(0, len(vectors), perturbation_batch):
                group = vectors[start : start + perturbation_batch]
                # Functional vmap is optional to avoid unsupported kernels on devices.
                value = torch.vmap(self.__call__, randomness="error")(group)
                values.append(value.detach().cpu())
        # vmap executes Python counters once per batch: expose physical query count
        # independently; counters.data_chunks denotes dispatched chunk batches.
        self.counters.setdefault("batched_loss_points", 0)
        self.counters["batched_loss_points"] += len(vectors)
        return torch.cat(values)


class WhitenedLandscape:
    def __init__(self, objective, reference, transform, perturbation_batch=4):
        self.objective, self.reference, self.transform = objective, reference, transform
        self.d = transform.shape[1]
        self.perturbation_batch = perturbation_batch
        with torch.no_grad():
            self.f0 = objective(reference).detach().cpu()
        self.gradient = (transform.T @ objective.gradient(reference)).detach().cpu()

    def signed_relative(self, y):
        """CPU output; sample vectors supplied explicitly; e(0)=0."""
        y = torch.as_tensor(y, dtype=self.reference.dtype, device=self.reference.device)
        if not bool(torch.isfinite(y).all()):
            raise ValueError("nonfinite whitened perturbation")
        if y.ndim == 1:
            y = y[None]
        values = []
        for start in range(0, len(y), self.perturbation_batch):
            group = y[start : start + self.perturbation_batch]
            vectors = self.reference[None] + group @ self.transform.T
            losses = self.objective.batch_values(vectors, self.perturbation_batch)
            cpu_y = group.detach().cpu()
            q = cpu_y.square().sum(dim=-1) / 2
            residual = losses - self.f0 - cpu_y @ self.gradient - q
            values.append(
                torch.where(
                    q > 0,
                    residual / q.clamp_min(torch.finfo(q.dtype).tiny),
                    torch.zeros_like(q),
                )
            )
        return torch.cat(values)
