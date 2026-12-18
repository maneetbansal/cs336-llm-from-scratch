import time

import torch


class PerformanceMonitor:
    def __init__(
        self,
        device: str,
        flops_per_token: int | None = None,
        peak_tflops: float | None = None,
    ):
        """
        Initialize a monitor for a specific compute device.
        """
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"

        self.run_start = None

        self.window_start = None

        self.window_steps = 0

        # Number of tokens proceessed in this step
        self.window_tokens = 0

        if peak_tflops is not None and peak_tflops <= 0:
            raise ValueError("peak_tflops must be positive")

        if flops_per_token is not None and flops_per_token <= 0:
            raise ValueError("flops_per_token must be positive")

        self.flops_per_token = flops_per_token
        self.peak_tflops = peak_tflops

    def start_run(self) -> None:
        """Start measuring the entire training run."""
        self.synchronize()
        self.run_start = time.perf_counter()

    def elapsed_time(self) -> float:
        """Return total elapsed wall-clock time in seconds."""
        if self.run_start is None:
            raise RuntimeError("Training run has not started")

        self.synchronize()
        return time.perf_counter() - self.run_start

    def synchronize(self) -> None:
        """
        Wait for outstanding GPU operations.
        No-op for CPU.
        """
        if self.is_cuda:
            torch.cuda.synchronize(self.device)

    def start_window(self) -> None:
        """
        Start a new measurement window.
        Reset counters and peak memory statistics.
        """
        if self.window_start is not None:
            raise RuntimeError("Measurement window already active")

        self.synchronize()

        if self.is_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)

        self.window_steps = 0
        self.window_tokens = 0

        self.window_start = time.perf_counter()

    def record_step(self, num_tokens: int) -> None:
        """
        Record one training iteration and its token count.
        Do not synchronize the GPU.
        """
        if self.window_start is None:
            raise RuntimeError("No active measurement window")

        self.window_steps += 1
        self.window_tokens += num_tokens

    def stop_window(self) -> dict:
        """
        Finish the measurement window.
        Calculate and return performance metrics.
        """

        if self.window_start is None:
            raise RuntimeError("No active measurement window")

        if self.window_steps == 0:
            raise RuntimeError("No steps recorded")

        self.synchronize()

        end_time = time.perf_counter()

        metrics = {}
        metrics["elapsed_seconds"] = end_time - self.window_start
        metrics["steps"] = self.window_steps
        metrics["tokens"] = self.window_tokens

        # Average step time in ms, during this window
        metrics["avg_step_time_ms"] = (metrics["elapsed_seconds"] / self.window_steps) * 1000

        metrics["tokens_per_sec"] = metrics["tokens"] / metrics["elapsed_seconds"]

        if self.is_cuda:
            metrics["peak_allocated_gib"] = torch.cuda.max_memory_allocated(self.device) / (1024**3)
            metrics["peak_reserved_gib"] = torch.cuda.max_memory_reserved(self.device) / (1024**3)

        if self.flops_per_token is not None:
            metrics["estimated_tflops"] = metrics["tokens_per_sec"] * self.flops_per_token / 1e12

            if self.peak_tflops is not None:
                metrics["mfu"] = metrics["estimated_tflops"] / self.peak_tflops

        self.window_start = None

        return metrics
