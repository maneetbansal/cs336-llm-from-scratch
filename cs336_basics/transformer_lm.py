import torch
from torch import nn

from cs336_basics.embedding import Embedding
from cs336_basics.linear import Linear
from cs336_basics.rms_norm import RMSNorm
from cs336_basics.transformer_block import TransformerBlock


class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        theta: float = 10000.0,
        device=None,
        dtype=None,
    ):
        super().__init__()

        # Create token embedding.
        # Input: token IDs
        # Output: vectors of size d_model
        self.embedding: Embedding = Embedding(
            num_embeddings=vocab_size, embedding_dim=d_model, device=device, dtype=dtype
        )

        # Create num_layers Transformer blocks
        # using nn.ModuleList.
        # Pass context_length as max_seq_len.
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    theta=theta,
                    max_seq_len=context_length,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(num_layers)
            ]
        )

        # Create a final RMSNorm.
        self.rms_norm_final: RMSNorm = RMSNorm(d_model=d_model, device=device, dtype=dtype)

        # Create LM head.
        # Linear(d_model -> vocab_size)
        self.lm_head = Linear(in_features=d_model, out_features=vocab_size, device=device, dtype=dtype)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:

        # Convert token IDs into embeddings.
        x = self.embedding(token_ids)

        # Pass embeddings through every block.
        for block in self.blocks:
            x = block(x)

        # Apply final RMSNorm.
        x = self.rms_norm_final(x)

        # Apply LM head to produce logits.

        return self.lm_head(x)
