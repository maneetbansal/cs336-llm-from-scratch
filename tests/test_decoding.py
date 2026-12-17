import pytest
import torch
from torch import nn

from cs336_basics.decoding import (
    generate,
    sample_next_token,
    top_p_filter,
)


def test_top_p_filter():
    probs = torch.tensor([[0.5, 0.25, 0.15, 0.10]])

    actual = top_p_filter(probs, top_p=0.8)

    expected = torch.tensor([[0.5 / 0.9, 0.25 / 0.9, 0.15 / 0.9, 0.0]])

    torch.testing.assert_close(actual, expected)


def test_top_p_unsorted():
    probs = torch.tensor([[0.10, 0.50, 0.15, 0.25]])

    actual = top_p_filter(probs, top_p=0.8)

    expected = torch.tensor([[0.0, 0.50 / 0.9, 0.15 / 0.9, 0.25 / 0.9]])

    torch.testing.assert_close(actual, expected)


def test_top_p_one():
    probs = torch.tensor([[0.5, 0.3, 0.2]])

    torch.testing.assert_close(
        top_p_filter(probs, top_p=1.0),
        probs,
    )


def test_top_p_single_token():
    probs = torch.tensor([[0.5, 0.3, 0.2]])

    expected = torch.tensor([[1.0, 0.0, 0.0]])

    torch.testing.assert_close(
        top_p_filter(probs, top_p=0.1),
        expected,
    )


def test_top_p_batched():
    probs = torch.tensor(
        [
            [0.7, 0.2, 0.1],
            [0.1, 0.2, 0.7],
        ]
    )

    expected = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    torch.testing.assert_close(
        top_p_filter(probs, top_p=0.6),
        expected,
    )


def test_greedy_sampling():
    logits = torch.tensor(
        [
            [1.0, 4.0, 2.0],
            [5.0, 1.0, 3.0],
        ]
    )

    actual = sample_next_token(logits, temperature=0)

    expected = torch.tensor([[1], [0]])

    torch.testing.assert_close(actual, expected)


def test_sampling_distribution():
    torch.manual_seed(42)

    probs = torch.tensor([0.6, 0.3, 0.1])
    logits = probs.log().expand(10_000, -1)

    samples = sample_next_token(logits)

    frequencies = torch.bincount(samples.flatten(), minlength=3).float() / 10_000

    torch.testing.assert_close(
        frequencies,
        probs,
        atol=0.02,
        rtol=0,
    )


def test_sampling_with_top_p():
    logits = torch.tensor([[0.6, 0.3, 0.1]]).log()
    logits = logits.expand(1000, -1)

    samples = sample_next_token(
        logits,
        temperature=1.0,
        top_p=0.8,
    )

    # Token 2 should never be sampled.
    assert torch.all(samples != 2)


class MockLanguageModel(nn.Module):
    """Predict the last token plus one."""

    def __init__(self):
        super().__init__()
        self.vocab_size = 100
        self.context_length = 128

    def forward(self, input_ids):
        assert not torch.is_grad_enabled()
        assert not self.training

        batch_size, seq_len = input_ids.shape

        logits = torch.full(
            (batch_size, seq_len, self.vocab_size),
            -100.0,
            device=input_ids.device,
        )

        next_ids = (input_ids + 1) % self.vocab_size

        logits.scatter_(
            dim=-1,
            index=next_ids.unsqueeze(-1),
            value=100.0,
        )

        return logits


def test_generate_max_tokens():
    model = MockLanguageModel()
    prompt = torch.tensor([[10, 20]])

    actual = generate(
        model,
        prompt,
        max_new_tokens=3,
        eos_token_id=99,
        temperature=0,
    )

    expected = torch.tensor([[10, 20, 21, 22, 23]])

    torch.testing.assert_close(actual, expected)


def test_generate_eos():
    model = MockLanguageModel()
    prompt = torch.tensor([[10, 20]])

    actual = generate(
        model,
        prompt,
        max_new_tokens=10,
        eos_token_id=22,
        temperature=0,
    )

    expected = torch.tensor([[10, 20, 21, 22]])

    torch.testing.assert_close(actual, expected)


def test_generate_zero_tokens():
    model = MockLanguageModel()
    prompt = torch.tensor([[10, 20]])

    actual = generate(
        model,
        prompt,
        max_new_tokens=0,
        eos_token_id=99,
    )

    torch.testing.assert_close(actual, prompt)


def test_generate_context_limit():
    model = MockLanguageModel()
    prompt = torch.tensor([[10, 20]])

    with pytest.raises(ValueError):
        generate(
            model,
            prompt,
            max_new_tokens=128,
            eos_token_id=99,
        )


def test_generate_restores_training_mode():
    model = MockLanguageModel()
    model.train()

    generate(
        model,
        torch.tensor([[10, 20]]),
        max_new_tokens=1,
        eos_token_id=99,
        temperature=0,
    )

    assert model.training
