import math
from collections.abc import Callable, Iterable

import torch
from torch import Tensor


class AdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")

        if not 0 <= betas[0] < 1:
            raise ValueError(f"Invalid beta1: {betas[0]}")

        if not 0 <= betas[1] < 1:
            raise ValueError(f"Invalid beta2: {betas[1]}")

        if eps < 0:
            raise ValueError(f"Invalid epsilon: {eps}")

        if weight_decay < 0:
            raise ValueError(f"Invalid weight decay: {weight_decay}")

        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }

        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Callable | None = None):
        loss = None

        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]

                # Lazy initialization of optimizer state
                state = self.state[p]

                if len(state) == 0:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)

                # Increment iteration count
                state["t"] += 1
                t = state["t"]

                # Calculate bias-corrected learning rate
                adjusted_lr = lr * (math.sqrt(1 - beta2**t) / (1 - beta1**t))

                # Apply weight decay
                p *= 1 - lr * weight_decay

                # Update first and second moments
                state["m"] = beta1 * state["m"] + (1 - beta1) * grad
                state["v"] = beta2 * state["v"] + (1 - beta2) * grad.square()

                # Update parameter in place
                p -= adjusted_lr * state["m"] / (state["v"].sqrt() + eps)

        return loss


def get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:

    # Phase 1: Linear warmup
    if it < warmup_iters:
        return (it / warmup_iters) * max_learning_rate

    # Phase 2: Cosine annealing
    if it <= cosine_cycle_iters:
        progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)

        decay = 0.5 * (1 + math.cos(math.pi * progress))

        return min_learning_rate + decay * (max_learning_rate - min_learning_rate)

    # Phase 3: Post-annealing
    return min_learning_rate


@torch.no_grad()
def gradient_clipping_baseline(
    parameters: Iterable[Tensor],
    max_l2_norm: float,
) -> None:
    """
    V1: Original implementation.

    The Python conditional introduces implicit
    CPU-GPU synchronization.
    """
    eps = 1e-6

    grads = [p.grad for p in parameters if p.grad is not None]

    if not grads:
        return

    total_squared_norm = sum(grad.square().sum() for grad in grads)

    total_norm = torch.sqrt(total_squared_norm)

    # Implicit synchronization on CUDA.
    if total_norm > max_l2_norm:
        scale = max_l2_norm / (total_norm + eps)

        for grad in grads:
            grad.mul_(scale)


@torch.no_grad()
def gradient_clipping_branchless(
    parameters: Iterable[Tensor],
    max_l2_norm: float,
) -> None:
    """
    V2: Eliminate implicit CPU-GPU synchronization.

    Keep the clipping decision on the device.
    """
    eps = 1e-6

    grads = [p.grad for p in parameters if p.grad is not None]

    if not grads:
        return

    total_squared_norm = sum(grad.square().sum() for grad in grads)

    total_norm = torch.sqrt(total_squared_norm)

    scale = max_l2_norm / (total_norm + eps)
    scale = torch.clamp(scale, max=1.0)

    for grad in grads:
        grad.mul_(scale)


@torch.no_grad()
def gradient_clipping_foreach(
    parameters: Iterable[Tensor],
    max_l2_norm: float,
) -> None:
    """
    V3: Eliminate implicit synchronization and
    optimize gradient scaling using multi-tensor operations.
    """
    eps = 1e-6

    grads = [p.grad for p in parameters if p.grad is not None]

    if not grads:
        return

    total_squared_norm = sum(grad.square().sum() for grad in grads)

    total_norm = torch.sqrt(total_squared_norm)

    scale = max_l2_norm / (total_norm + eps)
    scale = torch.clamp(scale, max=1.0)

    # Multi-tensor operation.
    torch._foreach_mul_(grads, scale)


GRADIENT_CLIPPING_IMPLEMENTATIONS = {
    "baseline": gradient_clipping_baseline,
    "branchless": gradient_clipping_branchless,
    "foreach": gradient_clipping_foreach,
}


def gradient_clipping(
    parameters: Iterable[Tensor],
    max_l2_norm: float,
    implementation: str = "branchless",
) -> None:
    """
    Dispatch to the selected gradient clipping implementation.
    """
    clipping_fn = GRADIENT_CLIPPING_IMPLEMENTATIONS[implementation]

    clipping_fn(parameters, max_l2_norm)
