# Security policy

Neuraxis is an academic decision-support prototype. It processes medical measurements, so security is part of the pipeline (DevSecOps).

## What is checked automatically (GitHub Actions, job "Security")

| Check | Tool | What it finds |
|---|---|---|
| Static analysis of the code | Bandit | dangerous Python code (injections, unsafe calls) |
| Vulnerable dependencies | pip-audit | libraries with known CVEs |
| Secrets in the repository | Gitleaks | passwords, tokens or keys committed by mistake |
| Docker image | Trivy | vulnerable OS packages and libraries in the image |
| Updates | Dependabot | weekly pull requests for outdated or vulnerable dependencies |

## How the service is protected

- API key required (`X-API-Key` header) on every route except `/health`; the key is read from the environment, never written in the code.
- Rate limit per client (60 requests per minute by default).
- Strict validation of the 30 input features; batch size limited to 500 samples.
- No patient data in the logs: only the route, the status code and the duration.
- The container runs as a non-root user, with a read-only file system and `no-new-privileges`.
- The service is meant to run inside the hospital network; no data is sent outside.

## Reporting a vulnerability

Please open a private security advisory on GitHub (Security tab → "Report a vulnerability") instead of a public issue.
