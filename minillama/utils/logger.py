"""Optional Weights & Biases + wall-clock experiment logger with graceful offline fallback."""

from __future__ import annotations

import time
from typing import Any


class ExperimentLogger:
    """Tracks training/validation metrics by step and wall-clock time (WandB optional)."""

    def __init__(
        self,
        project_name: str = "minillama",
        config: dict[str, Any] | None = None,
        run_name: str | None = None,
        enabled: bool = False,
    ):
        self.start_time = time.time()
        self.enabled = enabled
        self._wandb = None
        self.run = None

        if self.enabled:
            try:
                import wandb

                self._wandb = wandb
                self.run = wandb.init(project=project_name, config=config, name=run_name)
            except (ImportError, OSError, RuntimeError) as exc:
                print(f"[Logger] WandB unavailable ({exc}); falling back to console logging only.")
                self.enabled = False

    def log_metrics(
        self,
        step: int,
        train_loss: float | None = None,
        val_loss: float | None = None,
        lr: float | None = None,
        grad_norm: float | None = None,
        weight_norm: float | None = None,
    ) -> dict[str, float]:
        metrics: dict[str, float] = {
            "step": float(step),
            "wall_clock_time": time.time() - self.start_time,
        }
        if train_loss is not None:
            metrics["train/loss"] = train_loss
        if val_loss is not None:
            metrics["val/loss"] = val_loss
        if lr is not None:
            metrics["train/lr"] = lr
        if grad_norm is not None:
            metrics["train/grad_norm"] = grad_norm
        if weight_norm is not None:
            metrics["train/weight_norm"] = weight_norm

        if self.enabled and self._wandb is not None:
            self._wandb.log(metrics)
        return metrics

    def finish(self) -> None:
        if self.enabled and self._wandb is not None:
            self._wandb.finish()
