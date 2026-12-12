import torch
from torch import nn

from cs336_basics.rms_norm import RMSNorm
from cs336_basics.swiglu import SwiGLU
from cs336_basics.multi_head_self_attension import MultiHeadSelfAttention


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        theta: float = 10000.0,
        max_seq_len: int = 2048,
        device=None,
        dtype=None,
    ):
        super().__init__()

        # Create two independent RMSNorm modules.
        self.rms_norm_mha: RMSNorm = RMSNorm(d_model=d_model, device=device, dtype=dtype)
        self.rms_norm_ffn: RMSNorm = RMSNorm(d_model=d_model, device=device, dtype=dtype)

        # Create MultiHeadSelfAttention
        # with RoPE enabled.
        self.mha: MultiHeadSelfAttention = MultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            theta=theta,
            max_seq_len=max_seq_len,
            device=device,
            dtype=dtype,
            use_rope=True,
        )

        # Create SwiGLU using d_model and d_ff.
        self.swiglu: SwiGLU = SwiGLU(d_model=d_model, d_ff=d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # First pre-norm residual sub-layer.
        y = x + self.mha(self.rms_norm_mha(x))

        # Second pre-norm residual sub-layer.
        z = y + self.swiglu(self.rms_norm_ffn(y))

        return z
