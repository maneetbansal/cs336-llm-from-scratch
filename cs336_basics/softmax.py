import torch


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:

    # 1: Find maximum value along dim.
    # Remember broadcasting!
    x_max = x.max(dim=dim, keepdim=True).values

    # 2: Subtract maximum from x.
    norm = x - x_max

    # Calculate exponential values.
    e_x = torch.exp(norm)

    # Sum exponential values along dim.
    # Remember broadcasting again!
    sum = e_x.sum(dim=dim, keepdim=True)

    # Divide exponentials by their sum.

    return e_x / sum
