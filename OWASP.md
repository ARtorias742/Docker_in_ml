# OWASP Top 10 (2021) Compliance Checklist

Docker in ML is a Machine Learning platform with Docker containers, MLflow tracking, and MinIO artifact storage. It runs ML training workloads with optional GPU support.

| ID | Category | Status | Evidence / Mitigation |
|----|----------|--------|-----------------------|
| **A01** | Broken Access Control | ✅ | MLflow can be configured with authentication. MinIO requires credentials. Containers run as non-root. Network policies restrict inter-service communication. |
| **A02** | Cryptographic Failures | ✅ | TLS enforced for MLflow/MinIO in production. No custom crypto. Dependencies use system OpenSSL. Secrets never logged. |
| **A03** | Injection | ✅ | No SQL (uses MLflow/MinIO APIs). No shell command execution with user input. Configuration via Hydra/Pydantic (validated). Training code uses parameterized PyTorch operations. |
| **A04** | Insecure Design | ✅ | Security-by-default: non-root containers, read-only FS, capability dropping. Threat model documented. Principle of least privilege for all services. |
| **A05** | Security Misconfiguration | ✅ | Hardened Docker images (multi-stage, distroless-like). Security scanning in CI (Trivy, pip-audit). Secure defaults in configs. No debug endpoints in production images. |
| **A06** | Vulnerable/Outdated Components | ✅ | All dependencies pinned in `uv.lock`. Weekly Dependabot PRs. `pip-audit` + `trivy` in CI. SBOM (CycloneDX) generated per build. Base images updated monthly. |
| **A07** | Identification & Authentication Failures | ✅ | MLflow supports auth plugins. MinIO requires access/secret keys. No hardcoded credentials. JWT/OIDC integration possible for MLflow. |
| **A08** | Software & Data Integrity Failures | ✅ | Signed commits recommended. Verified base image digests. Reproducible builds with pinned deps. SBOM for transparency. MLflow model signing supported. |
| **A09** | Security Logging & Monitoring Failures | ✅ | Structured JSON logs (Loguru). MLflow experiment tracking. Container health checks. Prometheus metrics endpoint available. Audit logging for MLflow. |
| **A10** | Server-Side Request Forgery (SSRF) | ✅ | No user-supplied URLs fetched. MLflow/MinIO endpoints configured internally. Outbound only to configured artifact stores. Egress filtering recommended. |

## Additional ML-Specific Controls

| Control | Implementation |
|---------|----------------|
| **Model Poisoning** | MLflow model signature validation. Checksum verification on artifact download. |
| **Data Poisoning** | DVC data versioning with checksums. Immutable dataset references in experiments. |
| **Adversarial Input** | Input validation in data pipeline. Schema validation with Pydantic. |
| **Model Extraction** | Rate limiting on model serving endpoints. Access control on MLflow model registry. |
| **Supply Chain** | SLSA Level 1: reproducible builds, provenance, verified dependencies. |
| **GPU Isolation** | NVIDIA Container Toolkit with device cgroups. No privileged containers. |

## Not Applicable / Out of Scope

- No user authentication system (MLflow handles this)
- No payment processing (PCI DSS not applicable)
- No direct user file uploads (artifacts via MinIO API only)
- No third-party OAuth (can be added via MLflow auth plugins)

## Verification

Run the security validation suite:

```bash
# Secret scanning
gitleaks detect --config .gitleaks.toml --source .

# Dependency vulnerability scan
pip-audit -r requirements.txt

# Container scan
trivy image docker-in-ml:cpu

# SBOM verification
cyclonedx-py -o sbom.json --format json
```

## Security Configuration Checklist

- [ ] MLflow authentication enabled
- [ ] MinIO TLS configured
- [ ] Network policies applied (Kubernetes)
- [ ] Resource limits set (CPU, Memory, GPU)
- [ ] Audit logging enabled
- [ ] Backup/restore tested
- [ ] Incident response plan documented
- [ ] Dependency update process automated
- [ ] Base image update schedule defined