"""Analytic binary-logistic/tanh ray envelopes; numerical execution is remote.

This module imports no numerical framework at import time. Torch is imported
only when an envelope is constructed in the separately authorized execution
environment. Bounds are mathematical real-arithmetic bounds evaluated with
ordinary floating point, not interval-arithmetic certificates. No finite
probes of derivative suprema or dense higher derivative tensors are used.
"""

import math

# Safe elementary bounds. Formal notes also give sharper irrational suprema.
LOGISTIC_DERIVATIVE_BOUNDS = (None, 1.0, 0.25, 0.1, 0.125)
TANH_DERIVATIVE_BOUNDS = (1.0, 1.0, 1.0, 2.0, 5.0)


class NeuralEnvelopes:
    """Loss derivative bounds in the fixed whitened coordinates y -> w0+B y.

    Parameters follow the root experiment API. ``layout.unpack`` returns only
    active parameter names, while inactive parameters are frozen at ``model``.
    Binary targets must lie in [0,1]. Modes are ``logistic``, ``frozen_head``
    and ``full_mlp`` for a scalar linear logit or one-hidden-layer tanh logit.
    Quadratic L2 regularization, including biases, contributes nothing at
    orders three and four and therefore needs no argument here.

    ``directional(theta,R)`` bounds each ray 0 <= t <= R at y=t*theta.
    ``uniform(R)`` bounds every unit direction at every ||y|| <= R. The former
    may use a tighter one-sided head-weight interval. Unit directions are
    required when comparing the two bounds. ``third(theta)`` is the exact
    analytic D3 at the reference, not a finite-difference estimate.
    """

    def __init__(
        self,
        model,
        layout,
        reference_vector,
        inputs,
        targets,
        transform,
        mode,
        data_chunk=128,
    ):
        import torch

        if mode not in {"logistic", "frozen_head", "full_mlp"}:
            raise ValueError("unsupported analytic neural-envelope mode")
        if int(data_chunk) != data_chunk or data_chunk < 1:
            raise ValueError("data_chunk must be a positive integer")
        if reference_vector.ndim != 1 or reference_vector.numel() != layout.size:
            raise ValueError("reference vector does not match active layout")
        if transform.ndim != 2 or transform.shape[0] != layout.size:
            raise ValueError("transform must have active-parameter rows")
        if transform.shape[1] < 1:
            raise ValueError("at least one transformed direction is required")
        self.torch = torch
        self.layout = layout
        self.mode = mode
        self.reference_vector = reference_vector.detach().clone()
        self.transform = transform.detach().to(reference_vector)
        self.inputs = inputs.detach().to(reference_vector)
        self.targets = targets.detach().to(reference_vector).reshape(-1)
        self.data_chunk = int(data_chunk)
        self.direction_chunk = 64
        if self.inputs.ndim != 2 or len(self.inputs) != len(self.targets):
            raise ValueError("inputs must be a matrix aligned with binary targets")
        if len(self.inputs) == 0:
            raise ValueError("a nonempty fixed dataset is required")
        if any(
            not bool(torch.isfinite(value).all())
            for value in (
                self.reference_vector,
                self.transform,
                self.inputs,
                self.targets,
            )
        ):
            raise ValueError("finite parameters, transform and fixed data required")
        if bool(((self.targets < 0) | (self.targets > 1)).any()):
            raise ValueError("binary logistic targets must lie in [0,1]")
        self.parameters = {
            name: value.detach().to(reference_vector).clone()
            for name, value in model.named_parameters()
        }
        self.parameters.update(
            {
                name: value.detach().clone()
                for name, value in layout.unpack(self.reference_vector).items()
            }
        )
        expected = (
            {"linear.weight", "linear.bias"}
            if mode == "logistic"
            else {"head.weight", "head.bias"}
        )
        if mode == "full_mlp":
            expected |= {"hidden.weight", "hidden.bias"}
        if set(layout.names) != expected:
            raise ValueError("mode requires the specified complete active layer(s)")
        required = expected | (
            {"hidden.weight", "hidden.bias"} if mode == "frozen_head" else set()
        )
        if not required.issubset(self.parameters):
            raise ValueError("model is missing required linear/tanh parameters")
        output = "linear" if mode == "logistic" else "head"
        if self.parameters[f"{output}.weight"].shape[0] != 1:
            raise ValueError("analytic envelopes require exactly one scalar logit")
        if self.parameters[f"{output}.bias"].numel() != 1:
            raise ValueError("scalar output bias required")
        # These are views/copies of a parameter-to-subspace map, not derivative
        # tensors. Input chunks prevent storing dataset x hidden x d globally.
        columns = [
            layout.unpack(self.transform[:, index])
            for index in range(self.transform.shape[1])
        ]
        self.blocks = {
            name: torch.stack([column[name] for column in columns], dim=-1)
            for name in layout.names
        }

    def _radius(self, radius):
        if math.isnan(radius) or radius < 0:
            raise ValueError("radius must be nonnegative and not NaN")
        if self.mode == "full_mlp" and not math.isfinite(radius):
            raise ValueError("full-MLP envelopes require a finite trusted radius")
        return float(radius)

    def _theta(self, theta):
        torch = self.torch
        theta = torch.as_tensor(
            theta, device=self.transform.device, dtype=self.transform.dtype
        )
        if theta.ndim == 1:
            theta = theta.unsqueeze(0)
        if theta.ndim != 2 or theta.shape[1] != self.transform.shape[1]:
            raise ValueError("directions must have transformed coordinate columns")
        if len(theta) == 0 or not bool(torch.isfinite(theta).all()):
            raise ValueError("finite nonempty directions required")
        return theta

    def _zeros(self, count):
        return self.transform.new_zeros(count)

    def _chunks(self):
        for start in range(0, len(self.inputs), self.data_chunk):
            stop = min(start + self.data_chunk, len(self.inputs))
            yield self.inputs[start:stop], self.targets[start:stop]

    def _features(self, inputs):
        if self.mode == "logistic":
            return inputs
        return self.torch.tanh(
            inputs @ self.parameters["hidden.weight"].T + self.parameters["hidden.bias"]
        )

    def linear_features(self):
        """Return active-coordinate logit Jacobian, shape dataset x layout.size.

        Only logistic and frozen-head modes have fixed linear logit features.
        The columns follow layout.names exactly, including active output bias.
        This optional matrix is not a Hessian or a higher derivative tensor.
        """
        if self.mode == "full_mlp":
            raise ValueError("full MLP logits are not linear in active parameters")
        torch = self.torch
        rows = []
        for inputs, _ in self._chunks():
            features = self._features(inputs)
            pieces = [
                features
                if name.endswith(".weight")
                else features.new_ones((len(inputs), 1))
                for name in self.layout.names
            ]
            rows.append(torch.cat(pieces, dim=1))
        return torch.cat(rows, dim=0)

    def _linear_design(self, inputs):
        features = self._features(inputs)
        prefix = "linear" if self.mode == "logistic" else "head"
        design = features @ self.blocks[f"{prefix}.weight"][0]
        design += self.blocks[f"{prefix}.bias"][0]
        logits = features @ self.parameters[f"{prefix}.weight"][0]
        logits += self.parameters[f"{prefix}.bias"][0]
        return design, logits

    def _full_design(self, inputs):
        design = self.torch.einsum("bi,mid->bmd", inputs, self.blocks["hidden.weight"])
        design += self.blocks["hidden.bias"].unsqueeze(0)
        preactivation = (
            inputs @ self.parameters["hidden.weight"].T + self.parameters["hidden.bias"]
        )
        activation = self.torch.tanh(preactivation)
        return design, activation

    @staticmethod
    def _composition_bounds(logit_bounds):
        _, c1, c2, c3, c4 = LOGISTIC_DERIVATIVE_BOUNDS
        s1, s2, s3, s4 = logit_bounds
        k3 = c3 * s1**3 + 3 * c2 * s1 * s2 + c1 * s3
        k4 = (
            c4 * s1**4
            + 6 * c3 * s1**2 * s2
            + 3 * c2 * s2**2
            + 4 * c2 * s1 * s3
            + c1 * s4
        )
        return k3, k4

    @staticmethod
    def _logit_bounds(hidden_direction, head_direction, bias_direction, head_bound):
        """Broadcast direction x data x hidden arrays to direction x data."""
        l = TANH_DERIVATIVE_BOUNDS
        h = hidden_direction.abs()
        da = head_direction.abs()
        a = head_bound.unsqueeze(1)
        first = (a * l[1] * h).sum(dim=-1)
        first += (l[0] * da.sum(dim=-1) + bias_direction.abs()).unsqueeze(1)
        higher = [first]
        for order in (2, 3, 4):
            value = (a * l[order] * h**order).sum(dim=-1)
            value += (order * da.unsqueeze(1) * l[order - 1] * h ** (order - 1)).sum(
                dim=-1
            )
            higher.append(value)
        return higher

    def directional(self, theta, radius):
        """Ray-wise absolute D3/D4 bounds; one value per input direction.

        ``theta`` may be one vector or a matrix with one vector per row. The
        radius controls 0<=t<=radius along that vector; theta is not silently
        normalized. For unit theta the uniform bound dominates algebraically.
        Bounds average per-observation absolute bounds and are conservative
        with respect to cancellation in the empirical loss.
        """
        radius = self._radius(radius)
        theta = self._theta(theta)
        torch = self.torch
        totals = {"k3": self._zeros(len(theta)), "k4": self._zeros(len(theta))}
        for inputs, _ in self._chunks():
            if self.mode != "full_mlp":
                design, _ = self._linear_design(inputs)
                logit_direction = theta @ design.T
                totals["k3"] += (
                    LOGISTIC_DERIVATIVE_BOUNDS[3] * logit_direction.abs() ** 3
                ).sum(1)
                totals["k4"] += (
                    LOGISTIC_DERIVATIVE_BOUNDS[4] * logit_direction**4
                ).sum(1)
                continue
            design, _ = self._full_design(inputs)
            for start in range(0, len(theta), self.direction_chunk):
                directions = theta[start : start + self.direction_chunk]
                hidden_direction = torch.einsum("nd,bmd->nbm", directions, design)
                head_direction = directions @ self.blocks["head.weight"][0].T
                bias_direction = directions @ self.blocks["head.bias"][0]
                head = self.parameters["head.weight"][0].unsqueeze(0)
                head_bound = torch.maximum(
                    head.abs(), (head + radius * head_direction).abs()
                )
                k3, k4 = self._composition_bounds(
                    self._logit_bounds(
                        hidden_direction, head_direction, bias_direction, head_bound
                    )
                )
                stop = start + len(directions)
                totals["k3"][start:stop] += k3.sum(1)
                totals["k4"][start:stop] += k4.sum(1)
        return {key: value / len(self.inputs) for key, value in totals.items()}

    def uniform(self, radius):
        """Uniform ball envelopes for all unit whitened directions.

        Every row norm of the transformed parameter map is a justified
        supremum over the unit sphere; no finite directional maximum is used.
        Full-MLP output weights vary throughout the specified ball.
        """
        radius = self._radius(radius)
        torch = self.torch
        totals = {"k3": self._zeros(1), "k4": self._zeros(1)}
        if self.mode == "full_mlp":
            head_norm = torch.linalg.vector_norm(self.blocks["head.weight"][0], dim=-1)
            bias_norm = torch.linalg.vector_norm(self.blocks["head.bias"][0], dim=-1)
            head_bound = self.parameters["head.weight"][0].abs() + radius * head_norm
        for inputs, _ in self._chunks():
            if self.mode != "full_mlp":
                design, _ = self._linear_design(inputs)
                norms = torch.linalg.vector_norm(design, dim=-1)
                totals["k3"] += LOGISTIC_DERIVATIVE_BOUNDS[3] * (norms**3).sum()
                totals["k4"] += LOGISTIC_DERIVATIVE_BOUNDS[4] * (norms**4).sum()
                continue
            design, _ = self._full_design(inputs)
            hidden_norm = torch.linalg.vector_norm(design, dim=-1)
            k3, k4 = self._composition_bounds(
                self._logit_bounds(
                    hidden_norm.unsqueeze(0),
                    head_norm.unsqueeze(0),
                    bias_norm.reshape(1),
                    head_bound.unsqueeze(0),
                )
            )
            totals["k3"] += k3.sum()
            totals["k4"] += k4.sum()
        return {key: value[0] / len(self.inputs) for key, value in totals.items()}

    def third(self, theta):
        """Exact analytic D3 empirical loss at the fixed reference.

        This includes all hidden/head mixed parameter derivatives. It does
        not differentiate a frozen-feature approximation in full-MLP mode.
        Quadratic L2 contributes zero. The result is one scalar per theta.
        """
        theta = self._theta(theta)
        torch = self.torch
        total = self._zeros(len(theta))
        for inputs, targets in self._chunks():
            if self.mode != "full_mlp":
                design, logits = self._linear_design(inputs)
                probability = torch.sigmoid(logits)
                loss3 = probability * (1 - probability) * (1 - 2 * probability)
                total += ((theta @ design.T) ** 3 * loss3.unsqueeze(0)).sum(1)
                continue
            design, activation = self._full_design(inputs)
            phi1 = 1 - activation**2
            phi2 = -2 * activation * phi1
            phi3 = -2 + 8 * activation**2 - 6 * activation**4
            head = self.parameters["head.weight"][0]
            logits = activation @ head + self.parameters["head.bias"][0]
            probability = torch.sigmoid(logits)
            loss1 = probability - targets
            loss2 = probability * (1 - probability)
            loss3 = loss2 * (1 - 2 * probability)
            for start in range(0, len(theta), self.direction_chunk):
                directions = theta[start : start + self.direction_chunk]
                h = torch.einsum("nd,bmd->nbm", directions, design)
                da = directions @ self.blocks["head.weight"][0].T
                dc = directions @ self.blocks["head.bias"][0]
                s1 = (head * phi1 * h + da.unsqueeze(1) * activation).sum(
                    -1
                ) + dc.unsqueeze(1)
                s2 = (head * phi2 * h**2 + 2 * da.unsqueeze(1) * phi1 * h).sum(-1)
                s3 = (head * phi3 * h**3 + 3 * da.unsqueeze(1) * phi2 * h**2).sum(-1)
                value = loss3.unsqueeze(0) * s1**3
                value += 3 * loss2.unsqueeze(0) * s1 * s2 + loss1.unsqueeze(0) * s3
                total[start : start + len(directions)] += value.sum(1)
        return total / len(self.inputs)
