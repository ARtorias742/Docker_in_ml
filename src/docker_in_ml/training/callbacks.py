"""
Training callbacks for monitoring, checkpointing, and early stopping.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn


class Callback(ABC):
    """Base callback class."""

    @abstractmethod
    def on_fit_start(self, trainer: "Trainer"):
        pass

    @abstractmethod
    def on_fit_end(self, trainer: "Trainer"):
        pass

    @abstractmethod
    def on_epoch_start(self, trainer: "Trainer"):
        pass

    @abstractmethod
    def on_epoch_end(self, trainer: "Trainer", metrics: Dict[str, float]):
        pass

    @abstractmethod
    def on_train_epoch_start(self, trainer: "Trainer"):
        pass

    @abstractmethod
    def on_train_epoch_end(self, trainer: "Trainer"):
        pass

    @abstractmethod
    def on_train_batch_start(self, trainer: "Trainer", batch: Any, batch_idx: int):
        pass

    @abstractmethod
    def on_train_batch_end(self, trainer: "Trainer", loss: torch.Tensor, batch_idx: int):
        pass

    @abstractmethod
    def on_val_epoch_start(self, trainer: "Trainer"):
        pass

    @abstractmethod
    def on_val_epoch_end(self, trainer: "Trainer"):
        pass

    @abstractmethod
    def on_val_batch_start(self, trainer: "Trainer", batch: Any, batch_idx: int):
        pass

    @abstractmethod
    def on_val_batch_end(self, trainer: "Trainer", loss: torch.Tensor, batch_idx: int):
        pass

    # Default no-op implementations
    def on_fit_start(self, trainer: "Trainer"): pass
    def on_fit_end(self, trainer: "Trainer"): pass
    def on_epoch_start(self, trainer: "Trainer"): pass
    def on_epoch_end(self, trainer: "Trainer", metrics: Dict[str, float]): pass
    def on_train_epoch_start(self, trainer: "Trainer"): pass
    def on_train_epoch_end(self, trainer: "Trainer"): pass
    def on_train_batch_start(self, trainer: "Trainer", batch: Any, batch_idx: int): pass
    def on_train_batch_end(self, trainer: "Trainer", loss: torch.Tensor, batch_idx: int): pass
    def on_val_epoch_start(self, trainer: "Trainer"): pass
    def on_val_epoch_end(self, trainer: "Trainer"): pass
    def on_val_batch_start(self, trainer: "Trainer", batch: Any, batch_idx: int): pass
    def on_val_batch_end(self, trainer: "Trainer", loss: torch.Tensor, batch_idx: int): pass


class EarlyStopping(Callback):
    """
    Stop training when monitored metric stops improving.
    """

    def __init__(
        self,
        monitor: str = "val_loss",
        patience: int = 10,
        min_delta: float = 1e-4,
        mode: str = "min",
        verbose: bool = True,
    ):
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose

        self.best_score = float("inf") if mode == "min" else float("-inf")
        self.counter = 0
        self.stopped_epoch = 0

    def on_epoch_end(self, trainer: "Trainer", metrics: Dict[str, float]):
        current = metrics.get(self.monitor)
        if current is None:
            return

        if self.mode == "min":
            improved = current < self.best_score - self.min_delta
        else:
            improved = current > self.best_score + self.min_delta

        if improved:
            self.best_score = current
            self.counter = 0
        else:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping: {self.counter}/{self.patience} - no improvement in {self.monitor}")

            if self.counter >= self.patience:
                trainer._should_stop = True
                self.stopped_epoch = trainer.current_epoch
                if self.verbose:
                    print(f"EarlyStopping triggered at epoch {self.stopped_epoch}")


class ModelCheckpoint(Callback):
    """
    Save model checkpoints based on monitored metric.
    """

    def __init__(
        self,
        dirpath: Union[str, Path] = "checkpoints",
        filename: str = "epoch={epoch}-{val_loss:.4f}",
        monitor: str = "val_loss",
        mode: str = "min",
        save_top_k: int = 3,
        save_last: bool = True,
        save_weights_only: bool = False,
        verbose: bool = True,
    ):
        self.dirpath = Path(dirpath)
        self.filename = filename
        self.monitor = monitor
        self.mode = mode
        self.save_top_k = save_top_k
        self.save_last = save_last
        self.save_weights_only = save_weights_only
        self.verbose = verbose

        self.dirpath.mkdir(parents=True, exist_ok=True)
        self.best_models: list = []  # (score, path)
        self.last_path: Optional[Path] = None

    def on_epoch_end(self, trainer: "Trainer", metrics: Dict[str, float]):
        current = metrics.get(self.monitor)
        if current is None:
            return

        # Save best model
        if self._is_best(current):
            self._save_checkpoint(trainer, current, is_best=True)

        # Save last model
        if self.save_last:
            self._save_checkpoint(trainer, current, is_best=False, is_last=True)

        # Clean up old checkpoints
        self._cleanup()

    def _is_best(self, current: float) -> bool:
        if not self.best_models:
            return True

        if self.mode == "min":
            return current < self.best_models[0][0]
        return current > self.best_models[0][0]

    def _save_checkpoint(
        self,
        trainer: "Trainer",
        score: float,
        is_best: bool = False,
        is_last: bool = False,
    ):
        epoch = trainer.current_epoch
        filename = self.filename.format(epoch=epoch, **{"val_loss": score})
        if is_last:
            filename = f"last-{filename}"
        filepath = self.dirpath / f"{filename}.pt"

        if self.save_weights_only:
            state = trainer.model.state_dict()
        else:
            state = {
                "epoch": epoch,
                "model_state_dict": trainer.model.state_dict(),
                "optimizer_state_dict": trainer.optimizer.state_dict(),
                "scheduler_state_dict": trainer.scheduler.state_dict() if trainer.scheduler else None,
                "score": score,
                "metrics": {k: v for k, v in trainer._get_final_metrics().items()},
            }

        torch.save(state, filepath)

        if self.verbose:
            tag = "BEST" if is_best else ("LAST" if is_last else "SAVED")
            print(f"ModelCheckpoint: {tag} model saved to {filepath}")

        if is_best:
            self.best_models.append((score, filepath))
            self.best_models.sort(key=lambda x: x[0], reverse=(self.mode == "max"))

        if is_last:
            self.last_path = filepath

    def _cleanup(self):
        while len(self.best_models) > self.save_top_k:
            _, path = self.best_models.pop()
            if path.exists():
                path.unlink()


class LearningRateMonitor(Callback):
    """
    Log learning rate to MLflow/TensorBoard.
    """

    def __init__(self, logging_interval: str = "epoch"):
        self.logging_interval = logging_interval  # "epoch" or "step"

    def on_train_batch_end(self, trainer: "Trainer", loss: torch.Tensor, batch_idx: int):
        if self.logging_interval == "step" and trainer.mlflow_client:
            lr = trainer.optimizer.param_groups[0]["lr"]
            trainer.mlflow_client.log_metric("lr", lr, step=trainer.global_step)

    def on_epoch_end(self, trainer: "Trainer", metrics: Dict[str, float]):
        if self.logging_interval == "epoch" and trainer.mlflow_client:
            lr = trainer.optimizer.param_groups[0]["lr"]
            trainer.mlflow_client.log_metric("lr", lr, step=trainer.current_epoch)


class ProgressBar(Callback):
    """
    Display training progress bar.
    """

    def __init__(self, refresh_rate: int = 1):
        self.refresh_rate = refresh_rate
        self.enabled = True

    def on_train_epoch_start(self, trainer: "Trainer"):
        if self.enabled:
            print(f"\nEpoch {trainer.current_epoch}/{trainer.config.max_epochs}")

    def on_train_batch_end(self, trainer: "Trainer", loss: torch.Tensor, batch_idx: int):
        if self.enabled and batch_idx % self.refresh_rate == 0:
            print(f"  Batch {batch_idx:4d} | Loss: {loss.item():.4f}", end="\r")

    def on_epoch_end(self, trainer: "Trainer", metrics: Dict[str, float]):
        if self.enabled:
            metric_str = " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items())
            print(f"\n  {metric_str}")


class GradientMonitor(Callback):
    """
    Monitor gradient statistics.
    """

    def __init__(self, log_interval: int = 100):
        self.log_interval = log_interval

    def on_train_batch_end(self, trainer: "Trainer", loss: torch.Tensor, batch_idx: int):
        if batch_idx % self.log_interval == 0 and trainer.mlflow_client:
            grad_norm = 0.0
            param_count = 0
            for p in trainer.model.parameters():
                if p.grad is not None:
                    grad_norm += p.grad.data.norm(2).item() ** 2
                    param_count += 1
            if param_count > 0:
                grad_norm = grad_norm ** 0.5
                trainer.mlflow_client.log_metric("grad_norm", grad_norm, step=trainer.global_step)