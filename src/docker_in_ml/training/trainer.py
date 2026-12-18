"""
Trainer configuration and training loop.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from docker_in_ml.config import settings


@dataclass
class TrainerConfig:
    """Configuration for the Trainer."""

    # Training
    max_epochs: int = 100
    min_epochs: int = 1
    gradient_accumulation_steps: int = 1
    gradient_clip_val: Optional[float] = 1.0
    gradient_clip_algorithm: str = "norm"  # "norm" or "value"

    # Optimization
    optimizer: str = "adamw"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8

    # Scheduler
    scheduler: Optional[str] = "cosine"  # "cosine", "step", "reduce_on_plateau", None
    scheduler_params: Dict[str, Any] = field(default_factory=dict)
    warmup_epochs: int = 0
    warmup_start_lr: float = 1e-6

    # Logging & Checkpointing
    log_every_n_steps: int = 50
    val_check_interval: Union[int, float] = 1.0  # 1.0 = every epoch, 0.5 = twice per epoch
    save_top_k: int = 3
    monitor: str = "val_loss"
    mode: str = "min"  # "min" or "max"
    save_last: bool = True
    save_weights_only: bool = False

    # Early stopping
    early_stopping_patience: Optional[int] = 10
    early_stopping_min_delta: float = 1e-4

    # Precision
    precision: str = "32"  # "32", "16-mixed", "bf16-mixed"

    # Device
    accelerator: str = "auto"  # "auto", "cpu", "gpu", "tpu"
    devices: Union[int, List[int], str] = "auto"
    strategy: Optional[str] = None  # "ddp", "ddp_spawn", "deepspeed", etc.

    # Reproducibility
    seed: int = 42
    deterministic: bool = True
    benchmark: bool = False

    # Paths
    default_root_dir: Path = settings.outputs_dir
    experiment_name: Optional[str] = None

    # MLflow
    enable_mlflow: bool = True
    mlflow_experiment_name: Optional[str] = None

    def __post_init__(self):
        if self.experiment_name is None:
            self.experiment_name = settings.mlflow_experiment_name


class Trainer:
    """
    Training loop with callbacks, logging, and checkpointing.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[TrainerConfig] = None,
        callbacks: Optional[List["Callback"]] = None,
    ):
        self.model = model
        self.config = config or TrainerConfig()
        self.callbacks = callbacks or []

        # Set seed
        torch.manual_seed(self.config.seed)
        if self.config.deterministic:
            torch.use_deterministic_algorithms(True)
        if self.config.benchmark:
            torch.backends.cudnn.benchmark = True

        # Setup device
        self.device = self._setup_device()
        self.model.to(self.device)

        # Setup precision
        self.precision = self.config.precision
        self.scaler = torch.cuda.amp.GradScaler(enabled="16" in self.precision or "bf16" in self.precision)

        # Optimizer & scheduler
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()

        # MLflow
        self.mlflow_client = None
        if self.config.enable_mlflow:
            self._setup_mlflow()

        # State
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = float("inf") if self.config.mode == "min" else float("-inf")
        self.epochs_no_improve = 0

    def _setup_device(self) -> torch.device:
        """Setup training device."""
        if self.config.accelerator == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(self.config.accelerator)

    def _create_optimizer(self) -> Optimizer:
        """Create optimizer from config."""
        params = self.model.parameters()

        if self.config.optimizer.lower() == "adamw":
            return torch.optim.AdamW(
                params,
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                betas=self.config.betas,
                eps=self.config.eps,
            )
        elif self.config.optimizer.lower() == "adam":
            return torch.optim.Adam(
                params,
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                betas=self.config.betas,
                eps=self.config.eps,
            )
        elif self.config.optimizer.lower() == "sgd":
            return torch.optim.SGD(
                params,
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                momentum=0.9,
                nesterov=True,
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config.optimizer}")

    def _create_scheduler(self) -> Optional[LRScheduler]:
        """Create learning rate scheduler."""
        if self.config.scheduler is None:
            return None

        if self.config.scheduler.lower() == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.max_epochs - self.config.warmup_epochs,
                **self.config.scheduler_params,
            )
        elif self.config.scheduler.lower() == "step":
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                **self.config.scheduler_params,
            )
        elif self.config.scheduler.lower() == "reduce_on_plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode=self.config.mode,
                **self.config.scheduler_params,
            )
        return None

    def _setup_mlflow(self):
        """Setup MLflow tracking."""
        try:
            import mlflow
            mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
            mlflow.set_experiment(self.config.mlflow_experiment_name)
            self.mlflow_client = mlflow
        except ImportError:
            pass

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, float]:
        """
        Run training loop.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader (optional)

        Returns:
            Dictionary of final metrics
        """
        self._call_callbacks("on_fit_start")

        for epoch in range(self.config.min_epochs, self.config.max_epochs + 1):
            self.current_epoch = epoch
            self._call_callbacks("on_epoch_start")

            # Training epoch
            train_metrics = self._train_epoch(train_loader)

            # Validation epoch
            val_metrics = {}
            if val_loader is not None and self._should_validate(epoch):
                val_metrics = self._validate_epoch(val_loader)

            # Combine metrics
            metrics = {**train_metrics, **val_metrics}

            # Logging
            self._log_metrics(metrics, epoch)

            # Callbacks
            self._call_callbacks("on_epoch_end", metrics=metrics)

            # Scheduler step
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(metrics.get(self.config.monitor, 0))
                else:
                    self.scheduler.step()

            # Check early stopping
            if self._check_early_stopping(metrics):
                break

        self._call_callbacks("on_fit_end")
        return self._get_final_metrics()

    def _train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Run one training epoch."""
        self.model.train()
        self._call_callbacks("on_train_epoch_start")

        total_loss = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            self.global_step += 1
            self._call_callbacks("on_train_batch_start", batch=batch, batch_idx=batch_idx)

            # Forward pass
            loss = self._training_step(batch)

            # Backward pass
            self._backward_step(loss)

            # Optimizer step
            if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                self._optimizer_step()
                self.optimizer.zero_grad()

            total_loss += loss.item()
            num_batches += 1

            # Logging
            if batch_idx % self.config.log_every_n_steps == 0:
                self._log_step(loss.item(), "train")

            self._call_callbacks("on_train_batch_end", loss=loss, batch_idx=batch_idx)

        self._call_callbacks("on_train_epoch_end")
        return {"train_loss": total_loss / max(num_batches, 1)}

    def _training_step(self, batch: Any) -> torch.Tensor:
        """Single training step."""
        inputs, targets = self._prepare_batch(batch)

        with torch.cuda.amp.autocast(enabled="16" in self.precision or "bf16" in self.precision):
            outputs = self.model(inputs)
            loss = self._compute_loss(outputs, targets)

        return loss / self.config.gradient_accumulation_steps

    def _backward_step(self, loss: torch.Tensor):
        """Backward pass with gradient scaling."""
        self.scaler.scale(loss).backward()

    def _optimizer_step(self):
        """Optimizer step with gradient clipping."""
        if self.config.gradient_clip_val is not None:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.gradient_clip_val,
                norm_type=2 if self.config.gradient_clip_algorithm == "norm" else float("inf"),
            )

        self.scaler.step(self.optimizer)
        self.scaler.update()

    def _validate_epoch(self, val_loader: DataLoader) -> Dict[str, float]:
        """Run validation epoch."""
        self.model.eval()
        self._call_callbacks("on_val_epoch_start")

        total_loss = 0.0
        num_batches = 0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                self._call_callbacks("on_val_batch_start", batch=batch, batch_idx=batch_idx)

                inputs, targets = self._prepare_batch(batch)
                outputs = self.model(inputs)
                loss = self._compute_loss(outputs, targets)

                total_loss += loss.item()
                num_batches += 1

                all_preds.append(outputs)
                all_targets.append(targets)

                self._call_callbacks("on_val_batch_end", loss=loss, batch_idx=batch_idx)

        self._call_callbacks("on_val_epoch_end")

        metrics = {"val_loss": total_loss / max(num_batches, 1)}

        # Compute additional metrics if needed
        if all_preds:
            preds = torch.cat(all_preds)
            targets = torch.cat(all_targets)
            metrics.update(self._compute_metrics(preds, targets))

        return metrics

    def _prepare_batch(self, batch: Any) -> tuple:
        """Prepare batch for model (move to device, unpack)."""
        if isinstance(batch, (list, tuple)):
            inputs, targets = batch[0], batch[1]
        elif isinstance(batch, dict):
            inputs, targets = batch.get("input"), batch.get("target")
        else:
            raise ValueError(f"Unexpected batch format: {type(batch)}")

        return inputs.to(self.device), targets.to(self.device)

    def _compute_loss(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute loss."""
        return nn.functional.cross_entropy(outputs, targets)

    def _compute_metrics(self, preds: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        """Compute additional metrics."""
        metrics = {}
        preds_class = preds.argmax(dim=1)
        accuracy = (preds_class == targets).float().mean().item()
        metrics["val_accuracy"] = accuracy
        return metrics

    def _should_validate(self, epoch: int) -> bool:
        """Check if validation should run this epoch."""
        if isinstance(self.config.val_check_interval, int):
            return epoch % self.config.val_check_interval == 0
        return True

    def _check_early_stopping(self, metrics: Dict[str, float]) -> bool:
        """Check early stopping condition."""
        if self.config.early_stopping_patience is None:
            return False

        monitor_val = metrics.get(self.config.monitor)
        if monitor_val is None:
            return False

        if self.config.mode == "min":
            improved = monitor_val < self.best_metric - self.config.early_stopping_min_delta
        else:
            improved = monitor_val > self.best_metric + self.config.early_stopping_min_delta

        if improved:
            self.best_metric = monitor_val
            self.epochs_no_improve = 0
        else:
            self.epochs_no_improve += 1

        return self.epochs_no_improve >= self.config.early_stopping_patience

    def _call_callbacks(self, hook: str, **kwargs):
        """Call all callbacks for a hook."""
        for callback in self.callbacks:
            getattr(callback, hook)(self, **kwargs)

    def _log_metrics(self, metrics: Dict[str, float], epoch: int):
        """Log metrics to console and MLflow."""
        # Console
        metric_str = " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items())
        print(f"Epoch {epoch:3d} | {metric_str}")

        # MLflow
        if self.mlflow_client:
            for k, v in metrics.items():
                self.mlflow_client.log_metric(k, v, step=epoch)

    def _log_step(self, loss: float, split: str):
        """Log step metrics."""
        if self.mlflow_client:
            self.mlflow_client.log_metric(f"{split}_step_loss", loss, step=self.global_step)

    def _get_final_metrics(self) -> Dict[str, float]:
        """Get final metrics."""
        return {"best_metric": self.best_metric}