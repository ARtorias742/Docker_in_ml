"""
Integration tests for Docker builds and runtime.
Requires Docker to be available.
"""

import pytest
import subprocess
import sys

import docker


@pytest.mark.integration
@pytest.mark.docker
class TestDockerBuild:
    """Test Docker image builds."""

    @pytest.fixture(scope="class")
    def docker_client(self):
        """Get Docker client."""
        try:
            client = docker.from_env()
            client.ping()
            return client
        except Exception:
            pytest.skip("Docker not available")

    def test_cpu_image_build(self, docker_client, tmp_path):
        """Test CPU Docker image builds."""
        # Copy project to temp dir
        import shutil
        project_root = tmp_path / "docker-in-ml"
        shutil.copytree("/tmp/repo_upgrade/Docker_in_ml", project_root)

        # Build image
        image, logs = docker_client.images.build(
            path=str(project_root),
            target="cpu",
            tag="docker-in-ml:cpu-test",
            rm=True,
        )

        assert image is not None

    def test_gpu_image_build(self, docker_client, tmp_path):
        """Test GPU Docker image builds."""
        import shutil
        project_root = tmp_path / "docker-in-ml"
        shutil.copytree("/tmp/repo_upgrade/Docker_in_ml", project_root)

        image, logs = docker_client.images.build(
            path=str(project_root),
            target="gpu",
            tag="docker-in-ml:gpu-test",
            rm=True,
        )

        assert image is not None

    def test_cpu_image_runs(self, docker_client):
        """Test CPU image runs basic command."""
        container = docker_client.containers.run(
            "docker-in-ml:cpu-test",
            command=["python", "-c", "import torch; print(f'PyTorch {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"],
            remove=True,
            detach=False,
        )

        output = container.decode() if isinstance(container, bytes) else container
        assert "PyTorch" in output

    def test_dev_image_has_tools(self, docker_client):
        """Test dev image has development tools."""
        image, _ = docker_client.images.build(
            path="/tmp/repo_upgrade/Docker_in_ml",
            target="dev",
            tag="docker-in-ml:dev-test",
            rm=True,
        )

        # Check tools exist
        for tool in ["ruff", "mypy", "pytest", "pre-commit"]:
            result = docker_client.containers.run(
                "docker-in-ml:dev-test",
                command=["which", tool],
                remove=True,
            )
            assert tool in result.decode()


@pytest.mark.integration
class TestCompose:
    """Test Docker Compose services."""

    @pytest.fixture(scope="class")
    def compose_project(self, tmp_path):
        """Set up compose project."""
        import shutil
        project_root = tmp_path / "docker-in-ml"
        shutil.copytree("/tmp/repo_upgrade/Docker_in_ml", project_root)
        return project_root

    def test_compose_up(self, compose_project):
        """Test compose up."""
        result = subprocess.run(
            ["docker", "compose", "up", "-d", "mlflow"],
            cwd=compose_project,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0

        # Check service is running
        result = subprocess.run(
            ["docker", "compose", "ps"],
            cwd=compose_project,
            capture_output=True,
            text=True,
        )
        assert "mlflow" in result.stdout

    def test_compose_down(self, compose_project):
        """Test compose down."""
        result = subprocess.run(
            ["docker", "compose", "down"],
            cwd=compose_project,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "integration"])