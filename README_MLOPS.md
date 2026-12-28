# Neuraxis — MLOps pipeline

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
| Tracking | `src/train.py` | logs every run in **MLflow** (if installed) |
| Tests | `tests/` | data, model, pipeline, API |
| CI/CD | `.github/workflows/ml-pipeline.yml` | GitHub Actions: tests → training → quality gate → monitoring → Docker image |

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
make mlflow-ui        # experiment tracking on http://127.0.0.1:5000
```

With Docker:

```bash
make pipeline
make docker-build
make docker-run       # API on http://127.0.0.1:8000/docs
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"mode": "screening", "features": {"mean_radius": 17.99, "mean_texture": 10.38, "...": "the 30 features"}}'
```

## Automation with GitHub Actions

The workflow runs:
- at every **push** or **pull request** on `main`
- **every Monday** (scheduled retraining + monitoring)
- manually from the **Actions** tab ("Run workflow")

Jobs: **1. Tests** → **2. Train + quality gate + monitoring** (the model and reports are saved as an artifact) → **3. Build and test the Docker image**.
If the new model is not good enough, the quality gate fails and the workflow stops: a bad model never reaches production.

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
