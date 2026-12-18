# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial project scaffold with production-grade structure
- Multi-stage Dockerfile (cpu, gpu, dev, jupyter, prod targets)
- Comprehensive CI/CD pipeline with GitHub Actions
- MLflow integration for experiment tracking
- DVC for data versioning
- Hydra-based configuration management
- Pydantic Settings for type-safe config
- Trainer with callbacks (EarlyStopping, ModelCheckpoint, LRMonitor, ProgressBar)
- SimpleCNN and ResNet model architectures
- SimpleMLP and ResidualMLP for tabular data
- Data loading utilities with transforms
- Pre-commit hooks (ruff, mypy, gitleaks, commitizen)
- Security scanning (pip-audit, trivy, gitleaks)
- SBOM generation (CycloneDX)
- Docker Compose for local development

### Security
- Non-root user in all containers
- Read-only filesystem where possible
- Vulnerability scanning in CI
- Secret detection in CI and pre-commit
- Dependency pinning via uv.lock

## [0.1.0] - 2024-12-18

### Added
- Initial release
- Production-grade ML template with Docker, MLflow, DVC

## [1.0.0] — production baseline

### Added
- Production-grade baseline: CI, tests, docs, licensing, and containerization.
