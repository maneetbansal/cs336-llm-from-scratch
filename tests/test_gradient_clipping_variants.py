import pytest
import torch

from cs336_basics.optimizer import gradient_clipping


IMPLEMENTATIONS = [
    "baseline",
    "branchless",
    "foreach",
]


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("max_l2_norm", [0.1, 1.0, 10.0, 100.0])
def test_gradient_clipping_variants(
    implementation,
    max_l2_norm,
):
    torch.manual_seed(42)

    params = [
        torch.nn.Parameter(torch.randn(8, 16)),
        torch.nn.Parameter(torch.randn(16, 32)),
        torch.nn.Parameter(torch.randn(32)),
    ]

    for p in params:
        p.grad = torch.randn_like(p)

    reference_params = [torch.nn.Parameter(p.detach().clone()) for p in params]

    for p, ref in zip(params, reference_params):
        ref.grad = p.grad.clone()

    # Reference PyTorch implementation.
    torch.nn.utils.clip_grad_norm_(
        reference_params,
        max_l2_norm,
    )

    gradient_clipping(
        params,
        max_l2_norm,
        implementation=implementation,
    )

    for p, ref in zip(params, reference_params):
        torch.testing.assert_close(
            p.grad,
            ref.grad,
            rtol=1e-5,
            atol=1e-6,
        )


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_no_gradients(implementation):
    params = [
        torch.nn.Parameter(torch.randn(8, 16)),
    ]

    gradient_clipping(
        params,
        1.0,
        implementation=implementation,
    )

    assert params[0].grad is None


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_zero_gradients(implementation):
    p = torch.nn.Parameter(torch.randn(8, 16))
    p.grad = torch.zeros_like(p)

    gradient_clipping(
        [p],
        1.0,
        implementation=implementation,
    )

    assert torch.all(p.grad == 0)
