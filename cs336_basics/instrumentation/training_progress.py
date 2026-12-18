import math

import torch


class TrainingProgress:
    def __init__(self):
        self.window_losses: list[torch.Tensor] = []
        self.latest_lr: float | None = None

    def record_step(
        self,
        loss: torch.Tensor,
        lr: float,
    ) -> None:
        """
        Record the training loss and learning rate.
        Avoid introducing CPU-GPU synchronization.
        """
        self.window_losses.append(loss.detach())
        self.latest_lr = lr

    def collect_metrics(self) -> dict:
        """
        Return aggregated training progress metrics
        for the current window.
        """
        if not self.window_losses:
            raise RuntimeError("No window losses measured")

        if self.latest_lr is None:
            raise RuntimeError("No learnig rate has been measured")

        metrics = {}
        metrics["lr"] = self.latest_lr
        train_loss = torch.stack(self.window_losses).mean().item()
        metrics["train_loss"] = train_loss

        return metrics

    def collect_validation_metrics(
        self,
        val_loss: float,
    ) -> dict:
        """
        Return validation loss and perplexity.
        """
        metrics = {
            "val_loss": val_loss,
            "perplexity": math.exp(val_loss),
        }
        return metrics

    def reset(self) -> None:
        """
        Clear accumulated training progress.
        """
        self.window_losses = []
        self.latest_lr = 0
