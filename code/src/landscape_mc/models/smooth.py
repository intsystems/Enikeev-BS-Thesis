"""Optional PyTorch models and deterministic active-parameter packing.

Import this module only in the optional neural environment. No training or data
access occurs on import. Biases are included in explicit L2 regularization.
"""

from collections import OrderedDict

import torch
from torch import nn


class LogisticRegression(nn.Module):
    def __init__(self, input_dim=784):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, inputs):
        return self.linear(inputs.flatten(start_dim=1)).squeeze(-1)


class TanhMLP(nn.Module):
    def __init__(self, input_dim=784, width=32):
        super().__init__()
        self.hidden = nn.Linear(input_dim, width)
        self.head = nn.Linear(width, 1)

    def forward(self, inputs):
        hidden = torch.tanh(self.hidden(inputs.flatten(start_dim=1)))
        return self.head(hidden).squeeze(-1)


def make_model(kind, input_dim=784, width=32):
    if kind == "logistic":
        return LogisticRegression(input_dim)
    if kind == "mlp":
        return TanhMLP(input_dim, width)
    raise ValueError(f"unknown model {kind}")


def explicit_l2(parameters, coefficient):
    """lambda/2 times sum of ALL parameter squares, including all biases."""
    if coefficient < 0:
        raise ValueError("L2 coefficient must be nonnegative")
    values = list(parameters)
    if not values:
        raise ValueError("parameters cannot be empty")
    return coefficient / 2 * sum(p.square().sum() for p in values)


class ParameterLayout:
    """Stable named packing; unpack returns differentiable views, never copies."""

    def __init__(self, model, names=None):
        parameters = OrderedDict(model.named_parameters())
        self.names = tuple(parameters if names is None else names)
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("unique nonempty active parameter names required")
        self.shapes = OrderedDict((n, parameters[n].shape) for n in self.names)
        self.counts = OrderedDict((n, parameters[n].numel()) for n in self.names)
        self.size = sum(self.counts.values())

    def pack(self, model):
        parameters = dict(model.named_parameters())
        return torch.cat([parameters[n].reshape(-1) for n in self.names])

    def unpack(self, vector):
        if vector.ndim != 1 or vector.numel() != self.size:
            raise ValueError("flat parameter vector has wrong size")
        blocks, offset = OrderedDict(), 0
        for name in self.names:
            count = self.counts[name]
            blocks[name] = vector[offset : offset + count].reshape(self.shapes[name])
            offset += count
        return blocks

    def metadata(self):
        return {
            "names": list(self.names),
            "size": self.size,
            "shapes": {n: list(s) for n, s in self.shapes.items()},
        }
