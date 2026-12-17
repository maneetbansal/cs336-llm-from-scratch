import torch
from torch import nn
from cs336_basics.softmax import softmax

# Most of the code in this file is AI generated.


def top_p_filter(
    probs: torch.Tensor,
    top_p: float,
) -> torch.Tensor:
    """Filter and renormalize probabilities along the vocabulary dimension."""

    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")

    if top_p == 1.0:
        return probs

    # Sort probabilities in descending order.
    sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)

    # Calculate cumulative probability.
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    # Retain tokens until the cumulative probability reaches top_p.
    # Include the token that crosses the threshold.
    remove_mask = cumulative_probs >= top_p
    remove_mask[..., 1:] = remove_mask[..., :-1].clone()
    remove_mask[..., 0] = False

    # Remove low-probability tokens.
    sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)

    # Renormalize the remaining probabilities.
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)

    # Restore the original vocabulary ordering.
    return torch.zeros_like(probs).scatter(
        dim=-1,
        index=sorted_indices,
        src=sorted_probs,
    )


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """
    Sample the next token from logits.

    Args:
        logits: Tensor of shape (..., vocab_size).
        temperature: Sampling temperature. Zero means greedy decoding.
        top_p: Nucleus sampling threshold.

    Returns:
        Token IDs of shape (..., 1).
    """

    if temperature < 0:
        raise ValueError("temperature must be non-negative")

    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")

    # Temperature zero corresponds to greedy decoding.
    if temperature == 0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    # Apply temperature scaling.
    scaled_logits = logits.float() / temperature

    # Reuse our existing numerically stable softmax.
    probs = softmax(scaled_logits, dim=-1)

    # Apply nucleus sampling.
    probs = top_p_filter(probs, top_p)

    # Flatten batch dimensions for multinomial sampling.
    batch_shape = probs.shape[:-1]
    vocab_size = probs.shape[-1]

    next_token = torch.multinomial(
        probs.reshape(-1, vocab_size),
        num_samples=1,
    )

    return next_token.reshape(*batch_shape, 1)


@torch.no_grad()
def generate(
    model: nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> torch.Tensor:

    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("Expected input shape (1, seq_len)")

    if input_ids.shape[-1] == 0:
        raise ValueError("Prompt cannot be empty")

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")

    # Validate context length.
    context_length = getattr(model, "context_length", None)

    if context_length is not None and input_ids.shape[-1] + max_new_tokens > context_length:
        raise ValueError("Requested sequence exceeds context length")

    # Preserve the original model state.
    was_training = model.training
    model.eval()

    generated = input_ids

    try:
        for _ in range(max_new_tokens):
            # Forward pass.
            logits = model(generated)

            # Extract the last position's logits.
            next_token_logits = logits[:, -1, :]

            # Sample the next token.
            next_token = sample_next_token(
                next_token_logits,
                temperature=temperature,
                top_p=top_p,
            )

            # Append the generated token.
            generated = torch.cat([generated, next_token], dim=-1)

            # Stop on EOS.
            if next_token.item() == eos_token_id:
                break

        return generated

    finally:
        # Restore the original model state.
        model.train(was_training)
