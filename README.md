# Neuraxis — Breast Cancer Classification with an Artificial Neural Network

[![ML pipeline](https://github.com/sarahakremi/Neuraxis/actions/workflows/ml-pipeline.yml/badge.svg)](https://github.com/sarahakremi/Neuraxis/actions/workflows/ml-pipeline.yml)

Academic project · **Advanced Machine Learning** · ESPRIT School of Engineering · 2026–2027

We reproduce and improve the ANN of **Rahman et al. (2021)** (*PeerJ Computer Science*, 98.8% accuracy on WDBC)
to build a **decision-support tool** for the pathology department of a (fictional) university hospital.
The project follows the **TDSP** methodology, from Business Understanding to Customer Acceptance.

> Decision support only: the final diagnosis always belongs to the physician.

---

## Results

| Objective | Target | Result (150 runs) | Status |
|---|---|---|---|
| **DSO1** – reproduce the article | ≈ 98.8% accuracy | **98.91%** | ✅ Achieved |
| **DSO2** – exceed the article | > 98.8% | **99.63%**, never worse than the baseline (Wilcoxon p = 8.7×10⁻²²) | ✅ Achieved |
| **DSO3** – few missed cancers | recall ≥ 99.1% | **99.90%** in screening mode (99.00% in balanced mode) | ✅ Achieved |
| **DSO4** – robustness | ≥ 95% over random splits, ≥ 94% on generated hospitals, ≥ 99% with 10% missing values, more robust to noise and calibration | 96.59%; 94.0–95.6% (better recall than baseline); 99.52% (MICE); 98.19% vs 97.43% with 10% noise | ✅ Achieved |

**Final model:** `log(1+x)` + standardization → **ensemble of 3 ANNs** (1 hidden layer of 15 neurons, sigmoid, SGD lr 0.1,
early stopping on the validation loss) → **prudence rule** (malignant if at least one ANN says so).

- Missed cancers over 150 runs: **140 → 48** (three times fewer), with no false alarm.
- **Uncertainty zone** (0.3 < p < 0.7): only 1.95% of the cases, but 77% of the errors.
- **Explainability:** permutation importance (area, radius, concave points, texture) and per-patient what-if analysis.

## Repository structure

```
.
├── ANN-project-checkpoint.ipynb    # notebook: Business Understanding → Modeling
├── report/                         # LaTeX report (Overleaf) + PDF
│   ├── main.tex
│   ├── figures/
│   └── Report.pdf
├── config.yaml                     # all the pipeline parameters
├── src/                            # MLOps pipeline
│   ├── data.py        # data loading, validation, 70/15/15 split
│   ├── model.py       # log + scaler + 3 ANNs + prudence rule
│   ├── train.py       # training over 10 runs, candidate model
│   ├── evaluate.py    # quality gate (DSO1–DSO3)
│   ├── registry.py    # model versioning (production / archive)
│   ├── service.py     # prediction service (modes, uncertainty)
│   ├── predict.py     # batch scoring
│   ├── monitor.py     # data drift monitoring
│   └── simulate.py    # demo batches (normal / drifted)
├── api/app.py                      # FastAPI REST API
├── tests/                          # pytest
├── Dockerfile                      # API image (non-root)
├── docker-compose.yml              # one-command deployment
├── Makefile                        # one command per step
├── pyproject.toml                  # lint (Ruff) and security (Bandit) settings
├── SECURITY.md                     # security policy (DevSecOps)
└── .github/
    ├── workflows/ml-pipeline.yml   # CI/CD with GitHub Actions
    └── dependabot.yml              # automatic dependency updates
```

## Data

**Wisconsin Diagnostic Breast Cancer (WDBC)**, UCI: 569 patients (212 malignant, 357 benign),
30 measures of the cell nuclei computed from fine-needle aspiration images.
Loaded directly with `sklearn.datasets.load_breast_cancer`.

## Methodology (TDSP)

1. **Business Understanding** – hospital context, state of the art, 4 business objectives → 4 data science objectives.
2. **Data Acquisition & Understanding** – exploration, statistics, correlations, data quality.
3. **Modeling** – reproduction of the article, log transform, class balancing (ROS, SMOTE, Borderline-SMOTE),
   data generation (Gaussian noise, GMM), Taguchi L9 optimization, ANN ensembles, robustness check over 150 runs,
   missed-cancer analysis, generated hospital populations, missing values (mean, KNN, MICE), explainability.
4. **Deployment** – automated MLOps pipeline, quality gate, REST API, Docker, drift monitoring, CI/CD.
5. **Customer Acceptance** – validation against the business objectives, conditions of use, limits.

## Run the pipeline

```bash
python -m venv .venv && source .venv/bin/activate
make install      # dependencies
make test         # automated tests
make pipeline     # train + quality gate -> models/production
make simulate     # demo batches of new samples
make predict      # batch scoring -> reports/predictions.csv
make monitor      # drift check
make serve        # API on http://127.0.0.1:8000/docs
make lint         # code quality (Ruff)
make security     # Bandit + pip-audit (after make install-dev)
```

With Docker Compose:

```bash
make pipeline
cp .env.example .env   # put your own API key in .env
make compose-up        # API on http://127.0.0.1:8000/docs
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -H "X-API-Key: <your key>" \
     -d '{"mode": "screening", "features": {"mean_radius": 17.99, "...": "the 30 features"}}'
```

Two decision modes: **balanced** (threshold 0.5, best accuracy) and **screening**
(threshold chosen on the validation set, highest recall). Each answer flags uncertain cases
and measures outside the training range. More details in [`README_MLOPS.md`](README_MLOPS.md).

## CI/CD: MLOps + DevOps + DevSecOps

The GitHub Actions workflow runs on every push and pull request, every Monday, on each release, or manually:

**lint (Ruff) → security (Bandit, pip-audit, Gitleaks) → tests → training → quality gate → drift monitoring → Docker build → image scan (Trivy) → publication on GitHub Container Registry**

A model that does not meet DSO1–DSO3, code with a vulnerability or a committed secret, or an image with a critical
vulnerability never reaches production. Dependabot opens weekly pull requests for outdated dependencies.

## Security

The API requires an API key (`X-API-Key`), limits each client to 60 requests per minute, validates every input,
never logs patient data, and runs in a non-root, read-only container inside the hospital network. See [`SECURITY.md`](SECURITY.md).

## Limits

- One small dataset (86 test patients: one error = 1.16 points); results depend on the split
  (≈ 96.6–96.9% over random splits).
- Other populations are generated (GMM), not real patients from other hospitals; on an extra stress test made only of borderline patients the accuracy falls to ~73%, so these cases must be reviewed by the cytopathologist.
- Borderline tumors remain difficult; the tool needs the 30 measures, not the image.

## Reference

Rahman et al. (2021).
*Artificial Neural Network with Taguchi Method for Robust Classification Model to Improve Classification Accuracy of Breast Cancer.*
PeerJ Computer Science.

## Team

Sarah Akremi · Emna Laouini · Maram Ghazel · Hiba Dogui · Dhouha Belhaj · Eslem Zen

Supervised by **Wiem Trabelsi** — ESPRIT School of Engineering, Advanced Machine Learning, 2026–2027.
