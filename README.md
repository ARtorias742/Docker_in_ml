# Docker in ML

A production-ready template for running Machine Learning workloads in Docker containers with GPU support, experiment tracking, and reproducible environments.

## Features

- 🐳 **Multi-stage Docker builds** — Optimized images for CPU and GPU
- 🔬 **Experiment tracking** — MLflow integration with artifact storage
- 📊 **Reproducible environments** — Pinned dependencies with `uv` lockfiles
- 🎯 **GPU support** — NVIDIA CUDA base images with proper runtime
- 📦 **Data versioning** — DVC integration for datasets and models
- 🔒 **Security hardened** — Non-root user, vulnerability scanning, SBOM
- ⚡ **CI/CD ready** — GitHub Actions with lint, test, security, Docker build

## Quick Start

### Prerequisites

- Docker 24+ with BuildKit (`DOCKER_BUILDKIT=1`)
- NVIDIA Container Toolkit (for GPU support)
- Python 3.11+ (for local development)

### CPU Only

```bash
# Build the image
docker build --target cpu -t docker-in-ml:cpu .

# Run JupyterLab
docker run --rm -p 8888:8888 -v $(pwd):/workspace docker-in-ml:cpu
```

### GPU Support (NVIDIA)

```bash
# Build the GPU image
docker build --target gpu -t docker-in-ml:gpu .

# Run with GPU access
docker run --rm --gpus all -p 8888:8888 -v $(pwd):/workspace docker-in-ml:gpu
```

### With MLflow Tracking

```bash
# Start MLflow server
docker compose up -d mlflow

# Run training with tracking
docker compose run --rm trainer python train.py --experiment-name my-experiment
```

## Project Structure

```
docker-in-ml/
├── .github/workflows/     # CI/CD pipelines
├── configs/               # Hydra configuration files
├── data/                  # Data directory (gitignored, use DVC)
├── docker/                # Dockerfile variants
├── models/                # Model artifacts (gitignored, use DVC)
├── notebooks/             # Jupyter notebooks
├── src/docker_in_ml/      # Main package
│   ├── __init__.py
│   ├── config.py          # Pydantic settings
│   ├── data/              # Data loading & preprocessing
│   ├── models/            # Model definitions
│   ├── training/          # Training loops
│   └── utils/             # Utilities
├── tests/                 # Unit & integration tests
├── .dockerignore
├── .env.example
├── .gitignore
├── compose.yaml           # Docker Compose for services
├── Dockerfile             # Multi-stage build
├── pyproject.toml         # Project metadata & tool config
├── requirements.txt       # Pinned dependencies
├── requirements-dev.txt   # Dev dependencies
└── uv.lock                # Locked dependencies
```

## Configuration

All configuration is managed via **Hydra** configs in `configs/`:

```yaml
# configs/config.yaml
defaults:
  - data: mnist
  - model: cnn
  - training: default
  - mlflow: local
  - _self_

experiment_name: "docker-in-ml"
seed: 42
device: "auto"  # auto, cpu, cuda
```

Override via CLI:
```bash
python -m src.docker_in_ml.train +data=cifar10 training.epochs=50
```

## Development

### Install Dependencies

```bash
# Using uv (recommended)
pip install uv
uv sync --all-extras

# Or using pip
pip install -r requirements-dev.txt
pre-commit install
```

### Run Tests

```bash
# Unit tests
pytest tests/unit -v

# Integration tests (requires Docker)
pytest tests/integration -v

# With coverage
pytest --cov=src/docker_in_ml --cov-report=term-missing
```

### Lint & Type Check

```bash
ruff check .
ruff format .
mypy src/
```

## Training

```bash
# Basic training
python -m src.docker_in_ml.train

# With config overrides
python -m src.docker_in_ml.train model=resnet18 training.lr=1e-3

# Distributed training (multi-GPU)
torchrun --nproc_per_node=4 -m src.docker_in_ml.train
```

## Experiment Tracking

MLflow UI available at `http://localhost:5000` when running with `docker compose up mlflow`.

Track experiments programmatically:
```python
import mlflow

with mlflow.start_run():
    mlflow.log_param("learning_rate", 1e-3)
    mlflow.log_metric("accuracy", 0.95)
    mlflow.pytorch.log_model(model, "model")
```

## Data Versioning

Use DVC for large datasets and model artifacts:

```bash
# Initialize DVC (already configured)
dvc init

# Add data
dvc add data/raw/mnist
git add data/raw/mnist.dvc .gitignore

# Push to remote storage
dvc push
```

## Deployment

### Docker Image

```bash
# Build and push
docker buildx build --platform linux/amd64,linux/arm64 \
  -t ghcr.io/artorias742/docker-in-ml:latest --push .

# Scan for vulnerabilities
trivy image ghcr.io/artorias742/docker-in-ml:latest
```

### Kubernetes (Helm)

```bash
# Install via Helm
helm install docker-in-ml ./helm/docker-in-ml \
  --set image.tag=latest \
  --set resources.gpu.enabled=true
```

## Security

- **Non-root user** in all containers (UID 1000)
- **Read-only root filesystem** where possible
- **Vulnerability scanning** in CI (Trivy, pip-audit)
- **SBOM generation** (CycloneDX) on every build
- **Secret scanning** (Gitleaks) in CI and pre-commit
- **Dependency pinning** via `uv.lock`

## License

GPL-3.0-or-later — see [LICENSE](LICENSE).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for release history.