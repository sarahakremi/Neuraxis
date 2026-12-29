# Neuraxis — MLOps, DevOps and DevSecOps pipeline

This folder turns our notebook (`ANN-project-checkpoint.ipynb`) into an **automated pipeline**:
the model is validated, trained, checked, versioned, served through an API and monitored,
without running the notebook by hand.

## Architecture

```mermaid
flowchart LR
    A[Data<br/>WDBC] --> B[1. Data validation<br/>schema, missing values]
    B --> C[2. Training<br/>70/15/15 split, 10 runs]
    C --> D{3. Quality gate<br/>thresholds + vs production}
    D -- pass --> E[4. Model registry<br/>production + archive]
    D -- fail --> X[Rejected<br/>CI fails]
    E --> F[5. Serving<br/>FastAPI + Docker]
    E --> G[Batch scoring]
    F --> H[6. Monitoring<br/>data drift]
    G --> H
    H -- drift --> C
```

| Step | File | What it does |
|---|---|---|
| Configuration | `config.yaml` | all the parameters (ANN ensemble, decision modes, quality gate, monitoring) |
| 1. Data validation | `src/data.py` | checks the 30 columns, types, missing and negative values, duplicates |
| 2. Training | `src/model.py`, `src/train.py` | log + standardization + **3 ANNs with the prudence rule**, early stopping on the validation loss; evaluated on 10 initial weights; screening threshold chosen on validation; saves the **candidate** model |
| 3. Quality gate | `src/evaluate.py` | promotes the candidate to **production** only if it meets **DSO1–DSO3** (accuracy ≥ 98.8 %, recall, specificity, screening recall ≥ 99.1 %) and is not worse than the current production model |
| 4. Model registry | `src/registry.py` | `models/production`, `models/archive/<version>`, history in `models/registry.json` |
| 5. Serving | `api/app.py` | REST API (`/health`, `/model-info`, `/predict`, `/predict/batch`), `mode` = `balanced` or `screening`, uncertain cases flagged |
| Batch scoring | `src/predict.py` | predicts a whole CSV file of new samples |
| 6. Monitoring | `src/monitor.py` | detects data drift (mean shift, values outside the training range) and recommends retraining |
| Tracking | `src/train.py` | logs every run in **MLflow** (optional: `pip install -r requirements-tracking.txt`) |
| Tests | `tests/` | data, model, pipeline, API |
| CI/CD | `.github/workflows/ml-pipeline.yml` | GitHub Actions: lint → security → tests → training → quality gate → monitoring → image scan → image publication |
| DevOps | `pyproject.toml`, `docker-compose.yml`, `Makefile` | lint rules (Ruff), one-command deployment, image on GitHub Container Registry, releases |
| DevSecOps | `SECURITY.md`, `.gitleaks.toml`, `.github/dependabot.yml`, `api/app.py`, `Dockerfile` | Bandit, pip-audit, Gitleaks, Trivy, Dependabot, API key, rate limit, non-root container |

## Run it locally (WSL / Ubuntu)

```bash
python -m venv .venv && source .venv/bin/activate
make install          # install the dependencies
make test             # run the tests
make pipeline         # train + quality gate -> models/production
make simulate         # create demo batches of new samples
make predict          # batch scoring -> reports/predictions.csv
make monitor          # drift check
make serve            # API on http://127.0.0.1:8000/docs
make install-dev      # DevOps / DevSecOps tools
make lint             # code quality (Ruff)
make security         # Bandit + pip-audit
```

With Docker Compose (one command):

```bash
make pipeline
cp .env.example .env  # then put your own API key in .env
make compose-up       # API on http://127.0.0.1:8000/docs
make compose-down
```

Or pull the image published by the CI:

```bash
docker pull ghcr.io/sarahakremi/neuraxis-api:latest
docker run -p 8000:8000 -e NEURAXIS_API_KEY=<your key> ghcr.io/sarahakremi/neuraxis-api:latest
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -H "X-API-Key: <your key>" \
     -d '{"mode": "screening", "features": {"mean_radius": 17.99, "mean_texture": 10.38, "...": "the 30 features"}}'
```

## Automation with GitHub Actions

The workflow runs:
- at every **push** or **pull request** on `main`
- **every Monday** (scheduled retraining + monitoring)
- manually from the **Actions** tab ("Run workflow")

- when a **release** is published (e.g. `v1.0.0`): the image gets the version tag and the model is attached to the release

```mermaid
flowchart LR
    L[1. Lint<br/>Ruff] --> T[3. Tests<br/>pytest]
    S[2. Security<br/>Bandit, pip-audit, Gitleaks] --> R
    T --> R[4. Train + quality gate<br/>+ monitoring]
    R --> D[5. Docker build<br/>smoke test]
    D --> V[Trivy scan]
    V --> P[Publish image<br/>ghcr.io]
```

If the code is not clean, if a vulnerability or a secret is found, or if the new model is not good enough,
the workflow stops: **a bad or unsafe model never reaches production**.

## DevSecOps

See [`SECURITY.md`](SECURITY.md). The API requires the `X-API-Key` header (set `NEURAXIS_API_KEY`),
limits each client to 60 requests per minute, never logs patient data, and runs in a non-root, read-only container.

## Current model (production)

Final model of the Modeling phase: `log(1+x)` + standardization, **ensemble of 3 ANNs**
(1 hidden layer of 15 neurons, sigmoid, SGD learning rate 0.1, early stopping on the validation loss, patience 50)
and the **prudence rule** (malignant if at least one ANN says so).

| Mode | Threshold | Use |
|---|---|---|
| balanced | 0.5 | best accuracy (DSO2) |
| screening | chosen on validation (≈ 0.19) | almost no missed cancer (DSO3) |

Each answer also says if the case is **uncertain** (0.3 < p < 0.7) and must be reviewed by the cytopathologist,
and which features are outside the training range.

Pipeline run (fixed split, mean of 10 runs):

| Metric | Value |
|---|---|
| Accuracy (balanced) | 99.88 % |
| Recall (balanced) | 99.69 % |
| Specificity | 100 % |
| Recall (screening) | 100 % |
| Uncertain cases | 1.7 % |

(In the notebook, over 150 runs: accuracy 99.63 %, recall 99.00 %, screening recall 99.90 %.)

> Academic project — decision support only. The final diagnosis always belongs to the physician.
