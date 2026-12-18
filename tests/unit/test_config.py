"""
Unit tests for configuration module.
"""

import os
from pathlib import Path

import pytest

from docker_in_ml.config import Settings


class TestSettings:
    """Test configuration settings."""

    def test_default_values(self):
        """Test default configuration values."""
        settings = Settings()
        assert settings.app_name == "docker-in-ml"
        assert settings.debug is False
        assert settings.log_level == "INFO"
        assert settings.seed == 42
        assert settings.device == "auto"

    def test_device_torch_auto(self, monkeypatch):
        """Test device_torch property with auto."""
        monkeypatch.setattr("torch.cuda.is_available", lambda: False)
        settings = Settings(device="auto")
        assert settings.device_torch == "cpu"

    def test_device_torch_cuda(self, monkeypatch):
        """Test device_torch property with cuda."""
        monkeypatch.setattr("torch.cuda.is_available", lambda: True)
        settings = Settings(device="auto")
        assert settings.device_torch == "cuda"

    def test_device_torch_explicit_cpu(self):
        """Test device_torch with explicit cpu."""
        settings = Settings(device="cpu")
        assert settings.device_torch == "cpu"

    def test_device_torch_explicit_cuda(self):
        """Test device_torch with explicit cuda."""
        settings = Settings(device="cuda")
        assert settings.device_torch == "cuda"

    def test_env_override(self, monkeypatch):
        """Test environment variable override."""
        monkeypatch.setenv("APP_NAME", "custom-app")
        monkeypatch.setenv("SEED", "123")
        monkeypatch.setenv("LOG_LEVEL", "DEBUG")

        settings = Settings()
        assert settings.app_name == "custom-app"
        assert settings.seed == 123
        assert settings.log_level == "DEBUG"

    def test_path_expansion(self, monkeypatch):
        """Test path expansion with tilde."""
        monkeypatch.setenv("WORKSPACE_DIR", "~/my-workspace")
        settings = Settings()
        assert str(settings.workspace_dir).startswith("/home/") or str(settings.workspace_dir).startswith("/root/")

    def test_setup_directories(self, tmp_path):
        """Test directory creation."""
        settings = Settings(
            workspace_dir=tmp_path / "workspace",
            data_dir=tmp_path / "data",
            models_dir=tmp_path / "models",
        )
        settings.setup_directories()

        assert (tmp_path / "workspace").exists()
        assert (tmp_path / "data").exists()
        assert (tmp_path / "models").exists()