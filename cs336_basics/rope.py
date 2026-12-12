import torch
from torch import nn
from einops import rearrange


class RotaryPositionalEmbedding(nn.Module):
    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device=None,
    ):
        super().__init__()

        assert d_k % 2 == 0

        # One frequency per feature pair
        pair_indices = torch.arange(d_k // 2, device=device, dtype=torch.float32)

        freqs = 1.0 / (theta ** (2 * pair_indices / d_k))

        # Positions: 0, 1, ..., max_seq_len - 1
        positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)

        # Shape: (max_seq_len, d_k // 2)
        angles = positions[:, None] * freqs[None, :]

        self.register_buffer("cos_table", torch.cos(angles), persistent=False)

        self.register_buffer("sin_table", torch.sin(angles), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # 1. Select precomputed rotations for each token
        cos = self.cos_table[token_positions]
        sin = self.sin_table[token_positions]

        # 2. Split the last dimension into pairs
        pairs = rearrange(x, "... (pairs two) -> ... pairs two", two=2)

        # 3. Extract the two components of each pair
        a = pairs[..., 0]
        b = pairs[..., 1]

        # 4. Rotate using the assignment's clockwise convention
        a_rotated = a * cos - b * sin
        b_rotated = a * sin + b * cos

        # 5. Recombine the components
        rotated = torch.stack([a_rotated, b_rotated], dim=-1)

        # 6. Restore original shape
        return rearrange(rotated, "... pairs two -> ... (pairs two)")
