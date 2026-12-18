# Contributing to Docker in ML

Thank you for your interest in contributing! This document outlines the process for contributing to this project.

## Code of Conduct

By participating in this project, you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).

## How to Contribute

### Reporting Bugs

1. Check if the bug has already been reported in [Issues](https://github.com/ARtorias742/Docker_in_ml/issues)
2. If not, create a new issue using the **Bug Report** template
3. Include:
   - Clear description of the bug
   - Steps to reproduce
   - Expected vs actual behavior
   - Environment details (OS, Python version, Docker version, GPU if applicable)
   - Relevant logs or error messages

### Suggesting Features

1. Check existing [Issues](https://github.com/ARtorias742/Docker_in_ml/issues) and [Discussions](https://github.com/ARtorias742/Docker_in_ml/discussions)
2. Create a new issue using the **Feature Request** template
3. Describe the feature, use case, and any implementation ideas

### Pull Requests

1. Fork the repository
2. Create a feature branch: `git checkout -b feat/your-feature-name`
3. Make your changes
4. Run tests and linting locally:
   ```bash
   # Install dev dependencies
   pip install -r requirements-dev.txt
   pre-commit install

   # Run checks
   ruff check .
   ruff format .
   mypy src/
   pytest --cov=src/docker_in_ml
   ```
5. Commit with conventional commits:
   ```bash
   git commit -m "feat: add new model architecture"
   ```
6. Push to your fork and create a Pull Request
7. Fill out the PR template completely

## Development Setup

### Prerequisites

- Python 3.11+
- Docker 24+ with BuildKit
- NVIDIA Container Toolkit (for GPU support)
- uv (recommended) or pip

### Quick Start

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/Docker_in_ml.git
cd Docker_in_ml

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies with uv (recommended)
pip install uv
uv sync --all-extras

# Or with pip
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install

# Run tests
pytest
```

### Docker Development

```bash
# Build development image
docker build --target dev -t docker-in-ml:dev .

# Run with GPU
docker run --rm --gpus all -it -v $(pwd):/workspace docker-in-ml:dev bash

# Run JupyterLab
docker compose --profile dev up jupyter
```

## Coding Standards

### Python Style

- Follow [PEP 8](https://pep8.org/) with Ruff formatter (120 char line length)
- Type hints required for all public functions/classes
- Google-style docstrings for all public APIs
- Use `src/` layout for package

### Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>[optional scope]: <description>

[optional body]

[optional footer(s)]
```

Types:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation only
- `style`: Formatting, missing semicolons, etc.
- `refactor`: Code change that neither fixes a bug nor adds a feature
- `perf`: Performance improvement
- `test`: Adding missing tests
- `chore`: Maintenance tasks

Examples:
```
feat(models): add ResNet-50 architecture
fix(data): handle empty dataset in DataLoader
docs(readme): update quick start section
```

### Testing

- Write unit tests for all new functionality
- Aim for >80% coverage on critical paths
- Use pytest fixtures for test data
- Mark slow tests with `@pytest.mark.slow`
- Mark integration tests with `@pytest.mark.integration`
- Mark Docker tests with `@pytest.mark.docker`

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src/docker_in_ml --cov-report=html

# Run only unit tests
pytest tests/unit

# Run integration tests (requires Docker)
pytest tests/integration -m "integration and docker"
```

### Type Checking

```bash
mypy src/
```

All new code must pass strict type checking.

### Linting

```bash
ruff check .
ruff format .
```

All code must pass Ruff with zero warnings.

## Architecture Guidelines

### Adding New Models

1. Create model in `src/docker_in_ml/models/`
2. Export from `src/docker_in_ml/models/__init__.py`
3. Add config example in `configs/config.yaml`
4. Write unit tests in `tests/unit/test_models.py`
5. Update documentation

### Adding New Datasets

1. Add dataset loader in `src/docker_in_ml/data/dataset.py`
2. Add transforms in `src/docker_in_ml/data/transforms.py`
3. Register in `get_dataset()` and `get_transforms()`
4. Write tests in `tests/unit/test_data.py`

### Adding New Callbacks

1. Implement in `src/docker_in_ml/training/callbacks.py`
2. Inherit from `Callback` base class
3. Add to `configs/config.yaml` example
5. Write tests in `tests/unit/test_training.py`

## Security

- Never commit secrets, API keys, or credentials
- Use `.env.example` for environment variable templates
- Run `gitleaks` before committing
- Report security vulnerabilities privately (see SECURITY.md)

## License

By contributing, you agree that your contributions will be licensed under the project's [GPL-3.0-or-later](LICENSE) license.