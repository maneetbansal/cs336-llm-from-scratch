import argparse
from pathlib import Path

import numpy as np
import torch

from cs336_basics.checkpoint import load_checkpoint, save_checkpoint
from cs336_basics.get_batch import get_batch
from cs336_basics.instrumentation.experiment_logger import (
    ExperimentLogger,
)
from cs336_basics.instrumentation.flops_estimator import (
    estimate_training_flops_per_token,
)
from cs336_basics.instrumentation.performance_monitor import (
    PerformanceMonitor,
)
from cs336_basics.instrumentation.training_profiler import (
    profile_region,
    profile_training,
)
from cs336_basics.instrumentation.training_progress import (
    TrainingProgress,
)
from cs336_basics.loss import cross_entropy

# Match these import paths to your repo.
from cs336_basics.optimizer import GRADIENT_CLIPPING_IMPLEMENTATIONS, AdamW, get_lr_cosine_schedule, gradient_clipping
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

    parser.add_argument("--run-dir", type=Path, default=Path("runs/default"))
    parser.add_argument("--peak-tflops", type=float, default=None)
    parser.add_argument("--matmul-precision", choices=["highest", "high", "medium"], default="highest")
    parser.add_argument("--amp-dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--grad-clip-impl",
        choices=list(GRADIENT_CLIPPING_IMPLEMENTATIONS),
        default="branchless",
        help="Gradient clipping implementation to use",
    )

    # Baseline implementation performs gradient scaling conditionally. We want all three implementations to encounter comparable gradients. Let's introduce a seed parameter so that our experiments start with the same model initialization and, where the data loader uses the global RNG, the same sequence of training batches.
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--data-transfer-mode", choices=["baseline", "non_blocking", "pinned"], default="baseline")

    return parser.parse_args()


def batch_loss(model, tokens, args, fixed_batch=None):

    with profile_region("data_loading", args.profile):
        if fixed_batch is not None:
            inputs, targets = fixed_batch
        else:
            inputs, targets = get_batch(
                tokens,
                args.batch_size,
                args.context_length,
                args.device,
                transfer_mode=args.data_transfer_mode,
            )

    with (
        profile_region("forward_pass", args.profile),
        torch.autocast(
            device_type=torch.device(args.device).type,
            dtype=torch.bfloat16,
            enabled=args.amp_dtype == "bf16",
        ),
    ):
        logits = model(inputs)

    with profile_region("cross_entropy", args.profile):
        loss = cross_entropy(
            logits.float().flatten(0, 1),
            targets.flatten(),
        )

    return loss


def train_step(
    model,
    optimizer,
    train_tokens,
    iteration,
    args,
    fixed_batch=None,
):

    with profile_region("lr_schedule", args.profile):
        lr = get_lr_cosine_schedule(
            iteration,
            args.max_lr,
            args.min_lr,
            args.warmup_iterations,
            args.decay_iterations,
        )

        for group in optimizer.param_groups:
            group["lr"] = lr

    with profile_region("zero_grad", args.profile):
        optimizer.zero_grad(set_to_none=True)

    loss = batch_loss(
        model,
        train_tokens,
        args,
        fixed_batch,
    )

    with profile_region("backward_pass", args.profile):
        loss.backward()

    with profile_region("gradient_clipping", args.profile):
        gradient_clipping(
            model.parameters(),
            args.grad_clip,
            implementation=args.grad_clip_impl,
        )

    with profile_region("optimizer_step", args.profile):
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

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    torch.set_float32_matmul_precision(args.matmul_precision)

    print("Matmul precision:", torch.get_float32_matmul_precision())
    print("TF32 allowed:", torch.backends.cuda.matmul.allow_tf32)

    print(f"Gradient clipping implementation: {args.grad_clip_impl}")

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

    flops_per_token = estimate_training_flops_per_token(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
    )

    performance = PerformanceMonitor(
        device=args.device,
        flops_per_token=flops_per_token,
        peak_tflops=args.peak_tflops,
    )

    progress = TrainingProgress()

    logger = ExperimentLogger(output_dir=args.run_dir)

    tokens_per_step = args.batch_size * args.context_length

    num_params = sum(p.numel() for p in model.parameters())

    logger.save_config(
        {
            **vars(args),
            "num_params": num_params,
            "flops_per_token": flops_per_token,
            "tokens_per_step": tokens_per_step,
        }
    )

    if start_iteration >= args.max_iterations:
        print("No remaining training iterations")
        return

    if args.profile:
        profile_training(
            step_fn=lambda iteration: train_step(
                model,
                optimizer,
                train_tokens,
                iteration,
                args,
                fixed_batch,
            ),
            device=args.device,
            output_dir=args.run_dir / "profile",
            start_iteration=start_iteration,
        )

        return

    performance.start_run()
    performance.start_window()

    for iteration in range(start_iteration, args.max_iterations):
        loss, lr = train_step(
            model,
            optimizer,
            train_tokens,
            iteration,
            args,
            fixed_batch,
        )

        completed = iteration + 1

        performance.record_step(tokens_per_step)
        progress.record_step(loss, lr)

        should_log = completed % args.log_every == 0

        should_eval = completed % args.eval_every == 0

        should_checkpoint = completed % args.checkpoint_every == 0 or completed == args.max_iterations

        is_last_step = completed == args.max_iterations

        # Close the training measurement window before
        # evaluation or checkpointing.
        close_window = should_log or should_eval or should_checkpoint or is_last_step

        if close_window:
            performance_metrics = performance.stop_window()
            progress_metrics = progress.collect_metrics()

            logger.log(
                {
                    "type": "train",
                    "step": completed,
                    "total_tokens": completed * tokens_per_step,
                    "performance": performance_metrics,
                    "progress": progress_metrics,
                }
            )

            progress.reset()

        if should_eval:
            val_loss = evaluate(model, val_tokens, args)
            logger.log(
                {
                    "type": "validation",
                    "step": completed,
                    "progress": progress.collect_validation_metrics(val_loss),
                }
            )

        if should_checkpoint:
            save_checkpoint(
                model,
                optimizer,
                completed,
                args.checkpoint_path,
            )

        if close_window and not is_last_step:
            performance.start_window()

    total_time = performance.elapsed_time()
    total_steps = args.max_iterations - start_iteration
    total_tokens = total_steps * tokens_per_step

    logger.log(
        {
            "type": "summary",
            "total_training_seconds": total_time,
            "total_steps": total_steps,
            "total_tokens": total_tokens,
            "end_to_end_tokens_per_sec": total_tokens / total_time,
        }
    )

    print(f"\nTraining completed in {total_time:.2f} seconds")


if __name__ == "__main__":
    main()
