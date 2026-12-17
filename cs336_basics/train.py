import argparse
from pathlib import Path

import numpy as np
import torch

from cs336_basics.checkpoint import load_checkpoint, save_checkpoint
from cs336_basics.get_batch import get_batch
from cs336_basics.loss import cross_entropy

# Match these import paths to your repo.
from cs336_basics.optimizer import AdamW, get_lr_cosine_schedule, gradient_clipping
from cs336_basics.transformer_lm import TransformerLM


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--val-data", type=Path, required=True)
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--device", default="cpu")

    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=384)
    parser.add_argument("--rope-theta", type=float, default=10_000)

    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument("--max-lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-iterations", type=int, default=5)
    parser.add_argument("--decay-iterations", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--overfit-single-batch", action="store_true")

    return parser.parse_args()


def batch_loss(model, tokens, args, fixed_batch=None):
    if fixed_batch is not None:
        inputs, targets = fixed_batch
    else:
        inputs, targets = get_batch(
            tokens,
            args.batch_size,
            args.context_length,
            args.device,
        )

    logits = model(inputs)

    return cross_entropy(
        logits.flatten(0, 1),
        targets.flatten(),
    )


def train_step(model, optimizer, train_tokens, iteration, args, fixed_batch=None):
    lr = get_lr_cosine_schedule(
        iteration,
        args.max_lr,
        args.min_lr,
        args.warmup_iterations,
        args.decay_iterations,
    )
    for group in optimizer.param_groups:
        group["lr"] = lr

    optimizer.zero_grad(set_to_none=True)
    loss = batch_loss(model, train_tokens, args, fixed_batch)
    loss.backward()
    gradient_clipping(model.parameters(), args.grad_clip)
    optimizer.step()

    return loss.detach(), lr


@torch.no_grad()
def evaluate(model, val_tokens, args):
    model.eval()
    losses = [batch_loss(model, val_tokens, args) for _ in range(args.eval_batches)]
    model.train()
    return torch.stack(losses).mean().item()


def main():
    args = parse_args()
    train_tokens = np.load(args.train_data, mmap_mode="r")
    val_tokens = np.load(args.val_data, mmap_mode="r")

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        num_layers=args.num_layers,
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        theta=args.rope_theta,
        device=args.device,
    )
    optimizer = AdamW(
        model.parameters(),
        lr=args.max_lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    start_iteration = 0
    if args.resume_from is not None:
        start_iteration = load_checkpoint(args.resume_from, model, optimizer)

    args.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    model.train()

    fixed_batch = None

    if args.overfit_single_batch:
        fixed_batch = get_batch(
            train_tokens,
            args.batch_size,
            args.context_length,
            args.device,
        )
        print("Overfitting a single fixed minibatch")

    for iteration in range(start_iteration, args.max_iterations):
        loss, lr = train_step(model, optimizer, train_tokens, iteration, args, fixed_batch)
        completed = iteration + 1

        if completed % args.log_every == 0:
            print(f"step={completed} train_loss={loss.item():.4f} lr={lr:.3e}")

        if completed % args.eval_every == 0:
            val_loss = evaluate(model, val_tokens, args)
            print(f"step={completed} val_loss={val_loss:.4f}")

        if completed % args.checkpoint_every == 0 or completed == args.max_iterations:
            save_checkpoint(model, optimizer, completed, args.checkpoint_path)


if __name__ == "__main__":
    main()
