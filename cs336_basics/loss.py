import torch
from jaxtyping import Float, Int
from torch import Tensor


def cross_entropy(
    logits: Float[Tensor, "... vocab_size"],
    targets: Int[Tensor, "..."],
) -> Float[Tensor, ""]:
    """
    Compute the mean cross-entropy loss.

    Args:
        logits: Predicted logits of shape (..., vocab_size).
        targets: Correct token IDs of shape (...).

    Returns:
        Scalar tensor containing the average cross-entropy loss.
    """

    max_logits = logits.max(dim=-1, keepdim=True).values
    shifted_logits = logits - max_logits
    sum_logits = torch.exp(shifted_logits).sum(dim=-1, keepdim=True)
    log_sum_logits = torch.log(sum_logits)

    # 3. Extract logits corresponding to target token IDs
    target_logits = torch.gather(
        shifted_logits,
        dim=-1,
        index=targets.unsqueeze(-1),
    )

    # 4. Compute cross-entropy for each token
    loss = log_sum_logits - target_logits

    # 5. Average across all batch dimensions
    return loss.mean()
