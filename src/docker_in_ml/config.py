"""
Configuration management for docker-in-ml.

Uses Pydantic Settings for type-safe configuration with environment variable
support and validation.
"""

from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "docker-in-ml"
    debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "console"] = "json"

    # Paths
    workspace_dir: Path = Path("/workspace")
    data_dir: Path = Field(default_factory=lambda: Path("/workspace/data"))
    models_dir: Path = Field(default_factory=lambda: Path("/workspace/models"))
    outputs_dir: Path = Field(default_factory=lambda: Path("/workspace/outputs"))
    config_dir: Path = Field(default_factory=lambda: Path("/workspace/configs"))

    # MLflow
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "docker-in-ml"
    mlflow_artifact_root: Optional[str] = None

    # Weights & Biases
    wandb_api_key: Optional[str] = None
    wandb_project: str = "docker-in-ml"
    wandb_entity: Optional[str] = None

    # Hugging Face
    hf_token: Optional[str] = None
    hf_home: Optional[Path] = None

    # GPU
    cuda_visible_devices: str = "0"
    nvidia_visible_devices: str = "all"

    # Training defaults
    seed: int = 42
    device: Literal["auto", "cpu", "cuda"] = "auto"
    num_workers: int = 4
    pin_memory: bool = True

    @field_validator("workspace_dir", "data_dir", "models_dir", "outputs_dir", "config_dir", mode="before")
    @classmethod
    def expand_path(cls, v: str | Path) -> Path:
        return Path(v).expanduser().resolve()

    @property
    def device_torch(self) -> str:
        """Return torch device string."""
        if self.device == "auto":
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def setup_directories(self) -> None:
        """Create necessary directories."""
        for dir_path in [
            self.workspace_dir,
            self.data_dir,
            self.models_dir,
            self.outputs_dir,
            self.config_dir,
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()