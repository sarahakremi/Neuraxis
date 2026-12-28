# API image: serves the production model with FastAPI
# Build it after `make pipeline` (it needs models/production/)
FROM python:3.11-slim

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY config.yaml .
COPY src/ src/
COPY api/ api/
COPY models/production/ models/production/

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
