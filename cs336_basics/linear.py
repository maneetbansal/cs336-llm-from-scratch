import math

import torch
from einops import einsum
from torch import nn


class Linear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        device=None,
        dtype=None,
    ):
        super().__init__()

        # Allocate a weight tensor of the correct shape.
        # Respect device and dtype.
        self.weight = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))

        # Initialize it using trunc_normal_.
        std_dev = math.sqrt(2 / (in_features + out_features))
        torch.nn.init.trunc_normal_(tensor=self.weight, mean=0.0, std=std_dev, a=-3 * std_dev, b=3 * std_dev)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply the linear transformation.
        return einsum(x, self.weight, "... in_features, out_features in_features -> ... out_features")
