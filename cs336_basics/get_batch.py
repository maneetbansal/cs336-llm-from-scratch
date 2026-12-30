import numpy as np
import torch


def get_batch(
    x: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
    transfer_mode: str = "baseline",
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

    # Create CPU tensors sharing memory with NumPy arrays
    inputs = torch.from_numpy(inputs)
    targets = torch.from_numpy(targets)

    if transfer_mode == "baseline":
        return inputs.to(device), targets.to(device)

    elif transfer_mode == "non_blocking":
        return (
            inputs.to(device, non_blocking=True),
            targets.to(device, non_blocking=True),
        )

    elif transfer_mode == "pinned":
        return (
            inputs.pin_memory().to(device, non_blocking=True),
            targets.pin_memory().to(device, non_blocking=True),
        )

    else:
        raise ValueError(f"Unknown transfer mode: {transfer_mode}")
