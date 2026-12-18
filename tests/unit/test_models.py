"""
Unit tests for models module.
"""

import pytest
import torch

from docker_in_ml.models import SimpleCNN, SimpleMLP, resnet18, ResidualMLP


class TestSimpleCNN:
    """Test SimpleCNN model."""

    @pytest.fixture
    def model(self):
        return SimpleCNN(in_channels=3, num_classes=10, hidden_dims=[32, 64])

    def test_forward(self, model):
        """Test forward pass."""
        x = torch.randn(4, 3, 32, 32)
        output = model(x)
        assert output.shape == (4, 10)

    def test_forward_mnist(self):
        """Test forward pass with MNIST dimensions."""
        model = SimpleCNN(in_channels=1, num_classes=10)
        x = torch.randn(4, 1, 28, 28)
        output = model(x)
        assert output.shape == (4, 10)

    def test_parameters(self, model):
        """Test model has parameters."""
        params = list(model.parameters())
        assert len(params) > 0
        assert all(p.requires_grad for p in params)


class TestSimpleMLP:
    """Test SimpleMLP model."""

    @pytest.fixture
    def model(self):
        return SimpleMLP(input_dim=784, num_classes=10, hidden_dims=[256, 128])

    def test_forward(self, model):
        """Test forward pass."""
        x = torch.randn(4, 784)
        output = model(x)
        assert output.shape == (4, 10)

    def test_forward_2d(self, model):
        """Test forward pass with 2D input (flattened internally)."""
        x = torch.randn(4, 1, 28, 28)
        output = model(x)
        assert output.shape == (4, 10)

    def test_dropout(self):
        """Test dropout is applied."""
        model = SimpleMLP(input_dim=784, num_classes=10, dropout=0.5)
        model.train()
        x = torch.randn(4, 784)
        out1 = model(x)
        out2 = model(x)
        # With dropout, outputs should differ
        assert not torch.allclose(out1, out2)


class TestResNet:
    """Test ResNet models."""

    def test_resnet18(self):
        """Test ResNet-18 creation."""
        model = resnet18(num_classes=10, in_channels=3)
        x = torch.randn(2, 3, 32, 32)
        output = model(x)
        assert output.shape == (2, 10)

    def test_resnet18_mnist(self):
        """Test ResNet-18 with MNIST input."""
        model = resnet18(num_classes=10, in_channels=1)
        x = torch.randn(2, 1, 28, 28)
        output = model(x)
        assert output.shape == (2, 10)


class TestResidualMLP:
    """Test ResidualMLP model."""

    @pytest.fixture
    def model(self):
        return ResidualMLP(input_dim=784, num_classes=10, hidden_dim=256, num_layers=3)

    def test_forward(self, model):
        """Test forward pass."""
        x = torch.randn(4, 784)
        output = model(x)
        assert output.shape == (4, 10)

    def test_residual_connection(self, model):
        """Test residual connections work."""
        model.train()
        x = torch.randn(4, 784)
        out1 = model(x)
        out2 = model(x)
        # With dropout in residual blocks, outputs should differ
        assert not torch.allclose(out1, out2)