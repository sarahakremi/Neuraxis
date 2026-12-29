# API image: serves the production model with FastAPI
# Build it after `make pipeline` (it needs models/production/)
FROM python:3.11-slim

# links the image published on ghcr.io to the GitHub repository
LABEL org.opencontainers.image.source="https://github.com/sarahakremi/Neuraxis" \
      org.opencontainers.image.description="Neuraxis - breast cancer decision-support API"

# security: OS security updates + recent pip/setuptools (scanned by Trivy in the CI)
RUN apt-get update && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir --upgrade pip setuptools wheel

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY config.yaml .
COPY src/ src/
COPY api/ api/
COPY models/production/ models/production/

# security: never run the service as root
RUN useradd --create-home --uid 10001 neuraxis && chown -R neuraxis /app
USER neuraxis

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
