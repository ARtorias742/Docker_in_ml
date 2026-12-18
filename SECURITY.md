# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 0.1.x   | ✅        |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Instead, report them privately by emailing: **security@artorias.dev**

Or use GitHub's [Private Vulnerability Reporting](https://github.com/ARtorias742/Docker_in_ml/security/advisories/new).

### What to Include

- Description of the vulnerability
- Steps to reproduce
- Potential impact
- Any suggested fixes
- Your contact information

### Response Timeline

- **Acknowledgment**: Within 48 hours
- **Initial Assessment**: Within 5 business days
- **Fix Timeline**: Depends on severity
  - Critical: Within 7 days
  - High: Within 14 days
  - Medium: Within 30 days
  - Low: Within 90 days

## Security Measures

### Container Security

- All containers run as non-root user (UID 1000)
- Read-only root filesystem where possible
- Minimal base images (python:3.11-slim, nvidia/cuda:runtime)
- Multi-stage builds to reduce attack surface
- Health checks on all services

### Dependency Security

- All dependencies pinned in `uv.lock`
- Automated vulnerability scanning:
  - `pip-audit` in CI on every PR
  - `trivy` image scanning on every build
  - Dependabot weekly updates
- SBOM generation (CycloneDX) on every build

### Secret Management

- No secrets in code or Docker images
- `.env.example` template for required variables
- Gitleaks secret scanning in CI and pre-commit
- GitHub Secret Scanning enabled
- All secrets injected at runtime via environment

### Supply Chain Security

- Signed commits recommended
- Verified base image digests in Dockerfile
- Reproducible builds with pinned dependencies
- Provenance attestation for releases

## Best Practices for Users

### Running in Production

1. **Use specific image tags**, not `latest`
2. **Scan images** before deployment:
   ```bash
   trivy image ghcr.io/artorias742/docker-in-ml:v0.1.0
   ```
2. **Use secrets management** (Vault, SealedSecrets, etc.)
3. **Enable MLflow TLS** and authentication
4. **Restrict network access** to Minio/MLflow
5. **Monitor for vulnerabilities** regularly

### GPU Workloads

1. Use NVIDIA signed container images
2. Keep host drivers updated
3. Use `--gpus specific` instead of `--gpus all`
4. Set resource limits in Kubernetes

## Compliance

This project follows security best practices aligned with:

- **OWASP Top 10** (see [OWASP.md](OWASP.md))
- **CIS Docker Benchmark**
- **NIST Cybersecurity Framework**
- **SLSA Level 1** supply chain requirements

## Security Checklist for Releases

- [ ] All dependencies scanned with pip-audit
- [ ] Docker images scanned with trivy
- [ ] Gitleaks scan passes
- [ ] SBOM generated and published
- [ ] Provenance attestation created
- [ ] Release notes include security fixes
- [ ] CVE references documented

## Contact

For security concerns, contact:
- Email: security@artorias.dev
- GitHub: [Private Advisory](https://github.com/ARtorias742/Docker_in_ml/security/advisories/new)

We take security seriously and appreciate responsible disclosure.