"""
Unit tests for training module.
"""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from docker_in_ml.training import Trainer, TrainerConfig
from docker_in_ml.training.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    LearningRateMonitor,
    ProgressBar,
)
from docker_in_ml.models import SimpleCNN


class TestTrainerConfig:
    """Test TrainerConfig."""

    def test_default_config(self):
        """Test default configuration."""
        config = TrainerConfig()
        assert config.max_epochs == 100
        assert config.learning_rate == 1e-3
        assert config.optimizer == "adamw"
        assert config.scheduler == "cosine"

    def test_custom_config(self):
        """Test custom configuration."""
        config = TrainerConfig(
            max_epochs=10,
            learning_rate=1e-4,
            optimizer="sgd",
            scheduler="step",
        )
        assert config.max_epochs == 10
        assert config.learning_rate == 1e-4
        assert config.optimizer == "sgd"
        assert config.scheduler == "step"


class TestTrainer:
    """Test Trainer."""

    @pytest.fixture
    def model(self):
        return SimpleCNN(in_channels=1, num_classes=10)

    @pytest.fixture
    def dataloader(self):
        """Create dummy dataloader."""
        x = torch.randn(32, 1, 28, 28)
        y = torch.randint(0, 10, (32,))
        dataset = TensorDataset(x, y)
        return DataLoader(dataset, batch_size=8)

    def test_trainer_creation(self, model):
        """Test trainer instantiation."""
        config = TrainerConfig(max_epochs=2)
        trainer = Trainer(model, config)
        assert trainer.model is model
        assert trainer.config.max_epochs == 2

    def test_trainer_fit(self, model, dataloader):
        """Test training loop runs."""
        config = TrainerConfig(max_epochs=1, log_every_n_steps=10)
        trainer = Trainer(model, config)

        metrics = trainer.fit(dataloader, dataloader)

        assert "train_loss" in metrics
        assert trainer.current_epoch == 1

    def test_trainer_no_val(self, model, dataloader):
        """Test training without validation."""
        config = TrainerConfig(max_epochs=1)
        trainer = Trainer(model, config)

        metrics = trainer.fit(dataloader)

        assert "train_loss" in metrics
        assert "val_loss" not in metrics

    def test_precision_16(self, model, dataloader):
        """Test 16-bit precision training."""
        config = TrainerConfig(max_epochs=1, precision="16-mixed")
        trainer = Trainer(model, config)

        # Should not raise error
        metrics = trainer.fit(dataloader)
        assert "train_loss" in metrics


class TestCallbacks:
    """Test training callbacks."""

    def test_early_stopping(self):
        """Test EarlyStopping callback."""
        callback = EarlyStopping(monitor="val_loss", patience=2, mode="min")
        trainer = type("Trainer", (), {"current_epoch": 0})()

        # First epoch - improvement
        callback.on_epoch_end(trainer, {"val_loss": 1.0})
        assert callback.counter == 0
        assert callback.best_score == 1.0

        # Second epoch - improvement
        trainer.current_epoch = 1
        callback.on_epoch_end(trainer, {"val_loss": 0.5})
        assert callback.counter == 0
        assert callback.best_score == 0.5

        # Third epoch - no improvement
        trainer.current_epoch = 2
        callback.on_epoch_end(trainer, {"val_loss": 0.6})
        assert callback.counter == 1

        # Fourth epoch - no improvement -> stop
        trainer.current_epoch = 3
        callback.on_epoch_end(trainer, {"val_loss": 0.7})
        assert callback.counter == 2

    def test_model_checkpoint(self, tmp_path):
        """Test ModelCheckpoint callback."""
        callback = ModelCheckpoint(
            dirpath=tmp_path / "checkpoints",
            monitor="val_loss",
            mode="min",
            save_top_k=2,
        )

        class MockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 1)

            def state_dict(self):
                return {"linear.weight": torch.randn(1, 10)}

        class MockTrainer:
            def __init__(self):
                self.current_epoch = 0
                self.model = MockModel()
                self.optimizer = torch.optim.Adam(self.model.parameters())
                self.scheduler = None

        trainer = MockTrainer()

        # First epoch - best
        callback.on_epoch_end(trainer, {"val_loss": 1.0})
        assert len(list((tmp_path / "checkpoints").glob("*.pt"))) == 1

        # Second epoch - better
        trainer.current_epoch = 1
        callback.on_epoch_end(trainer, {"val_loss": 0.5})
        assert len(list((tmp_path / "checkpoints").glob("*.pt"))) == 2

    def test_lr_monitor(self):
        """Test LearningRateMonitor callback."""
        callback = LearningRateMonitor(logging_interval="epoch")

        class MockTrainer:
            def __init__(self):
                self.current_epoch = 0
                self.global_step = 0
                self.optimizer = torch.optim.Adam([torch.nn.Parameter(torch.randn(1))], lr=1e-3)
                self.mlflow_client = type("MLflow", (), {"log_metric": lambda *a, **k: None})()

        trainer = MockTrainer()
        callback.on_epoch_end(trainer, {})  # Should not raise

    def test_progress_bar(self, capsys):
        """Test ProgressBar callback."""
        callback = ProgressBar(refresh_rate=1)

        class MockTrainer:
            def __init__(self):
                self.current_epoch = 0
                self.config = type("Config", (), {"max_epochs": 10})()

        trainer = MockTrainer()
        callback.on_train_epoch_start(trainer)
        captured = capsys.readouterr()
        assert "Epoch 0/10" in captured.out