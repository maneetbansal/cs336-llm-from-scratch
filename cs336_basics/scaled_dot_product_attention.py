import math

import torch
from einops import einsum

from cs336_basics.softmax import softmax


def scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:

    # Compute Q @ K.T
    # Transpose only the last two dimensions.
    q_k = einsum(Q, K, "... query d_k, ... key d_k -> ... query key")

    # Divide scores by sqrt(d_k).
    d_k = Q.shape[-1]
    scaled_scores = q_k / math.sqrt(d_k)

    # Apply boolean mask if provided.
    # True = allowed, False = blocked.
    # Replace blocked scores with -inf.
    if mask is not None:
        scaled_scores = scaled_scores.masked_fill(~mask, float("-inf"))

    # Apply your custom softmax
    # over the final (key) dimension.
    attention_weights = softmax(scaled_scores, -1)

    # Multiply attention probabilities by V.
    return einsum(attention_weights, V, "... query key, ... key d_v -> ... query d_v")
