from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.profiler import (
    ProfilerActivity,
    profile,
    record_function,
)


def profile_region(name: str, enabled: bool):
    """
    Annotate a region of code when profiling is enabled.
    """
    return record_function(name) if enabled else nullcontext()


def profile_training(
    step_fn: Callable[[int], object],
    device: str,
    output_dir: Path,
    warmup_steps: int = 10,
    active_steps: int = 3,
    start_iteration: int = 0,
) -> None:
    """
    Warm up the device and profile a small number of
    training iterations.
    """
    device = torch.device(device)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    activities = [ProfilerActivity.CPU]

    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    # Run warmup iterations without profiling.
    for iteration in range(
        start_iteration,
        start_iteration + warmup_steps,
    ):
        step_fn(iteration)

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    # Capture a few actual training steps.
    with profile(activities=activities) as prof:
        for iteration in range(
            start_iteration + warmup_steps,
            start_iteration + warmup_steps + active_steps,
        ):
            with record_function("training_step"):
                step_fn(iteration)

    # Generate operator summary.
    sort_by = "self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total"

    summary = prof.key_averages().table(
        sort_by=sort_by,
        row_limit=30,
    )

    print(summary)

    (output_dir / "operator_summary.txt").write_text(summary)

    prof.export_chrome_trace(str(output_dir / "training_trace.json"))
