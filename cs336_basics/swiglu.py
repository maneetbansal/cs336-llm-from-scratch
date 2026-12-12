import torch
from torch import nn, sigmoid

from cs336_basics.linear import Linear


class SwiGLU(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()

        # Determine d_ff if not provided.
        # Approximately 8/3 * d_model.
        # Round to a multiple of 64.
        if d_ff is None:
            d_ff = round((8 / 3) * d_model / 64) * 64

        # Create W1 using your Linear class.
        self.w1 = Linear(d_model, d_ff, device, dtype)

        # Create W2 using your Linear class.
        self.w2 = Linear(d_ff, d_model, device, dtype)

        # Create W3 using your Linear class.
        self.w3 = Linear(d_model, d_ff, device, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply W1, then SiLU.
        gate = self.silu(self.w1(x))
        # Apply W3.
        value = self.w3(x)
        # Multiply both branches element-wise.
        hidden = gate * value

        # Apply W2 and return the result.
        return self.w2(hidden)

    def silu(self, x: torch.Tensor) -> torch.Tensor:
        return x * sigmoid(x)
