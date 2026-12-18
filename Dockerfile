# Multi-stage Dockerfile for ML workloads
# Supports both CPU and GPU builds via --target

# =============================================================================
# Base Stage - Common dependencies
# =============================================================================
FROM python:3.11-slim AS base

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd -m -u 1000 -s /bin/bash mluser

# Set up Python environment
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_VERSION=0.2.0

# Install uv for fast dependency resolution
RUN pip install --no-cache-dir "uv==$UV_VERSION"

WORKDIR /workspace

# =============================================================================
# CPU Stage - Optimized for CPU-only workloads
# =============================================================================
FROM base AS cpu

# Copy dependency files
COPY pyproject.toml requirements.txt requirements-dev.txt uv.lock* ./

# Install dependencies with uv (uses cache)
RUN uv sync --frozen --no-dev --extra cpu 2>/dev/null || uv pip install --system -r requirements.txt

# Copy source code
COPY --chown=mluser:mluser src/ ./src/
COPY --chown=mluser:mluser configs/ ./configs/
COPY --chown=mluser:mluser tests/ ./tests/

USER mluser

# Default command
CMD ["python", "-m", "src.docker_in_ml.train", "--help"]

# =============================================================================
# GPU Stage - NVIDIA CUDA support
# =============================================================================
FROM nvidia/cuda:12.2.0-runtime-ubuntu22.04 AS gpu

# System dependencies for GPU
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3.11-dev \
    git \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd -m -u 1000 -s /bin/bash mluser

# Python environment
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_VERSION=0.2.0

# Install uv
RUN python3.11 -m pip install --no-cache-dir "uv==$UV_VERSION"

WORKDIR /workspace

# Copy dependency files
COPY pyproject.toml requirements.txt requirements-dev.txt uv.lock* ./

# Install with GPU extras
RUN uv sync --frozen --no-dev --extra gpu 2>/dev/null || uv pip install --system -r requirements.txt

# Copy source code
COPY --chown=mluser:mluser src/ ./src/
COPY --chown=mluser:mluser configs/ ./configs/
COPY --chown=mluser:mluser tests/ ./tests/

USER mluser

CMD ["python", "-m", "src.docker_in_ml.train", "--help"]

# =============================================================================
# Development Stage - Includes dev tools
# =============================================================================
FROM cpu AS dev

USER root

# Install dev dependencies
RUN uv sync --frozen --all-extras 2>/dev/null || uv pip install --system -r requirements-dev.txt

# Install pre-commit
RUN uv pip install --system pre-commit

USER mluser

CMD ["bash"]

# =============================================================================
# Jupyter Stage - For interactive development
# =============================================================================
FROM dev AS jupyter

USER root
RUN uv pip install --system jupyterlab==4.2.0 ipywidgets==8.1.2 matplotlib==3.8.4 seaborn==0.13.2
USER mluser

EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--NotebookApp.token=''"]

# =============================================================================
# Production Stage - Minimal runtime
# =============================================================================
FROM cpu AS prod

# Only copy necessary runtime files
COPY --from=cpu --chown=mluser:mluser /workspace/src ./src
COPY --from=cpu --chown=mluser:mluser /workspace/configs ./configs

# Remove test files
RUN rm -rf tests/

USER mluser

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import torch; print('OK')" || exit 1

ENTRYPOINT ["python", "-m", "src.docker_in_ml.train"]