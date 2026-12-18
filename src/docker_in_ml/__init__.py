"""
docker-in-ml - Production-ready ML workloads in Docker with GPU support.

A template for running Machine Learning workloads in Docker containers with
experiment tracking, reproducible environments, and security hardening.
"""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("docker-in-ml")
except PackageNotFoundError:
    __version__ = "0.1.0-dev"

__author__ = "ARtorias742"
__license__ = "GPL-3.0-or-later"
__email__ = "security@artorias.dev"

__all__ = [
    "__version__",
    "__author__",
    "__license__",
    "__email__",
]