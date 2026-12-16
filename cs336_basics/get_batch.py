import numpy as np
import torch


def get_batch(
    x: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_starts = len(x) - context_length
    if num_starts <= 0:
        raise ValueError("Dataset must contain at least context_length + 1 tokens.")

    starts = np.random.randint(0, num_starts, size=batch_size)

    inputs = np.empty((batch_size, context_length), dtype=np.int64)
    targets = np.empty_like(inputs)

    for row, start in enumerate(starts):
        window = x[start : start + context_length + 1]
        inputs[row] = window[:-1]
        targets[row] = window[1:]

    return (
        torch.as_tensor(inputs, dtype=torch.long, device=device),
        torch.as_tensor(targets, dtype=torch.long, device=device),
    )
