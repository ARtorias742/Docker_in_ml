"""
Unit tests for data module.
"""

import pytest
import torch
from torchvision.transforms import Compose

from docker_in_ml.data import get_dataset, get_dataloader, get_transforms
from docker_in_ml.data.dataset import DictDataset
from docker_in_ml.data.transforms import get_train_transforms, get_eval_transforms


class TestDataModule:
    """Test data loading utilities."""

    def test_get_dataset_mnist(self):
        """Test MNIST dataset loading."""
        dataset = get_dataset("mnist", train=True, download=False)
        assert len(dataset) > 0

    def test_get_dataset_cifar10(self):
        """Test CIFAR-10 dataset loading."""
        dataset = get_dataset("cifar10", train=True, download=False)
        assert len(dataset) > 0

    def test_get_dataset_invalid(self):
        """Test invalid dataset name."""
        with pytest.raises(ValueError, match="Unknown dataset"):
            get_dataset("invalid_dataset", download=False)

    def test_get_dataloader(self):
        """Test DataLoader creation."""
        dataset = get_dataset("mnist", train=True, download=False)
        loader = get_dataloader(dataset, batch_size=32)

        assert isinstance(loader, torch.utils.data.DataLoader)
        assert loader.batch_size == 32

    def test_split_dataset(self):
        """Test dataset splitting."""
        from docker_in_ml.data.dataset import split_dataset

        dataset = get_dataset("mnist", train=True, download=False)
        train_ds, val_ds, test_ds = split_dataset(dataset, (0.8, 0.1, 0.1))

        assert len(train_ds) + len(val_ds) + len(test_ds) == len(dataset)

    def test_dict_dataset(self):
        """Test DictDataset wrapper."""
        dataset = get_dataset("mnist", train=True, download=False)
        dict_ds = DictDataset(dataset)

        item = dict_ds[0]
        assert isinstance(item, dict)
        assert "input" in item
        assert "target" in item


class TestTransforms:
    """Test transform pipelines."""

    def test_get_train_transforms_mnist(self):
        """Test MNIST training transforms."""
        transforms = get_train_transforms("mnist")
        assert isinstance(transforms, Compose)

    def test_get_train_transforms_cifar10(self):
        """Test CIFAR-10 training transforms."""
        transforms = get_train_transforms("cifar10")
        assert isinstance(transforms, Compose)

    def test_get_eval_transforms(self):
        """Test evaluation transforms."""
        transforms = get_eval_transforms("cifar10")
        assert isinstance(transforms, Compose)

    def test_get_transforms_train(self):
        """Test get_transforms for training."""
        transforms = get_transforms("cifar10", train=True)
        assert isinstance(transforms, Compose)

    def test_get_transforms_eval(self):
        """Test get_transforms for evaluation."""
        transforms = get_transforms("cifar10", train=False)
        assert isinstance(transforms, Compose)

    def test_transforms_output_shape(self):
        """Test transform output shape."""
        from PIL import Image

        transforms = get_transforms("mnist", train=False)
        img = Image.new("L", (28, 28), color=128)
        tensor = transforms(img)

        assert tensor.shape == (1, 28, 28)
        assert tensor.dtype == torch.float32