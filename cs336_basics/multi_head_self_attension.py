import torch
from einops import rearrange
from torch import nn

from cs336_basics.linear import Linear
from cs336_basics.rope import RotaryPositionalEmbedding
from cs336_basics.scaled_dot_product_attention import scaled_dot_product_attention


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        theta: float = 10000.0,
        max_seq_len: int = 2048,
        device=None,
        dtype=None,
        use_rope: bool = False,
    ):
        super().__init__()

        assert d_model % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Create four Linear modules:
        # q_proj, k_proj, v_proj, o_proj
        self.q_proj = Linear(in_features=d_model, out_features=d_model, device=device, dtype=dtype)
        self.k_proj = Linear(in_features=d_model, out_features=d_model, device=device, dtype=dtype)
        self.v_proj = Linear(in_features=d_model, out_features=d_model, device=device, dtype=dtype)
        self.o_proj = Linear(in_features=d_model, out_features=d_model, device=device, dtype=dtype)

        # Construct RoPE using head_dim.
        self.rope = (
            RotaryPositionalEmbedding(theta=theta, d_k=self.head_dim, max_seq_len=max_seq_len, device=device)
            if use_rope
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:

        seq_len = x.shape[-2]

        # Project Q, K, V.
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # Split projections into heads.
        # Shape: (batch, heads, seq, head_dim)
        Q = rearrange(
            Q,
            "batch seq (heads head_dim) -> batch heads seq head_dim",
            heads=self.num_heads,
        )
        K = rearrange(
            K,
            "batch seq (heads head_dim) -> batch heads seq head_dim",
            heads=self.num_heads,
        )
        V = rearrange(
            V,
            "batch seq (heads head_dim) -> batch heads seq head_dim",
            heads=self.num_heads,
        )

        if self.rope:
            # Apply RoPE to Q and K.

            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device)

            # Put the head dimension in the correct place for broadcasting.
            # For positions of shape (batch, seq), this gives (batch, 1, seq).
            if token_positions.ndim == x.ndim - 1:
                token_positions = token_positions.unsqueeze(-2)

            Q = self.rope(Q, token_positions)
            K = self.rope(K, token_positions)

        # Construct causal boolean mask.
        mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device))

        # Call scaled_dot_product_attention.
        output = scaled_dot_product_attention(Q, K, V, mask)

        # Concatenate heads.
        output = rearrange(output, "batch heads seq head_dim -> batch seq (heads head_dim)")

        # Apply output projection.

        return self.o_proj(output)
