import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device=None,
        dtype=None,
    ):
        super().__init__()

        # Store epsilon.
        self.eps = eps

        # Create a trainable scaling vector
        # of shape (d_model,), initialized to ones.
        self.weight = nn.Parameter(torch.ones((d_model), device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # Remember original dtype.
        in_dtype = x.dtype

        # Convert x to float32.
        x = x.to(torch.float32)

        # Compute mean of squared values
        # along final dimension.
        # Normalize using RMS and epsilon.
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        x = x / rms

        # Apply learnable gamma.
        x = x * self.weight.float()
        # Return original dtype.
        x = x.to(in_dtype)
        return x
