# ===== Neuraxis MLOps pipeline =====
PYTHON ?= python

.PHONY: help install install-dev lint security test train evaluate pipeline simulate predict monitor serve docker-build docker-run compose-up compose-down mlflow-ui clean

help:            ## show the commands
	@grep -E "^[a-z-]+:.*##" Makefile | sed "s/:.*##/ ->/"

install:         ## install the dependencies
	$(PYTHON) -m pip install -r requirements.txt

install-dev:     ## install the DevOps / DevSecOps tools (ruff, bandit, pip-audit)
	$(PYTHON) -m pip install -r requirements-dev.txt

lint:            ## DevOps: check the code quality with Ruff
	ruff check src api tests

security:        ## DevSecOps: static analysis (Bandit) + vulnerable dependencies (pip-audit)
	bandit -c pyproject.toml -r src api -ll
	pip-audit -r requirements-api.txt

test:            ## run the automated tests
	$(PYTHON) -m pytest -v

train:           ## validate the data and train a candidate model (3 ANNs, 10 runs)
	$(PYTHON) -m src.train

evaluate:        ## quality gate: promote the candidate to production if it is good enough
	$(PYTHON) -m src.evaluate

pipeline: train evaluate   ## full training pipeline (train + quality gate)

simulate:        ## create demo batches of new samples (normal + drifted)
	$(PYTHON) -m src.simulate
	$(PYTHON) -m src.simulate --drift

predict:         ## batch scoring of data/new_samples.csv
	$(PYTHON) -m src.predict --input data/new_samples.csv --output reports/predictions.csv

monitor:         ## data drift check on data/new_samples.csv
	$(PYTHON) -m src.monitor --input data/new_samples.csv

serve:           ## start the API on http://127.0.0.1:8000/docs
	$(PYTHON) -m uvicorn api.app:app --reload

docker-build:    ## build the API image (run `make pipeline` before)
	docker build -t neuraxis-api .

docker-run:      ## run the API container on port 8000 (set NEURAXIS_API_KEY first)
	docker run --rm -p 8000:8000 -e NEURAXIS_API_KEY=$${NEURAXIS_API_KEY:?set NEURAXIS_API_KEY} neuraxis-api

compose-up:      ## run the service with Docker Compose (needs a .env file, see .env.example)
	docker compose up -d --build

compose-down:    ## stop the service
	docker compose down

mlflow-ui:       ## open the MLflow tracking UI (pip install -r requirements-tracking.txt first)
	mlflow ui

clean:           ## remove generated files
	rm -rf models reports mlruns .pytest_cache data/new_samples.csv data/drifted_samples.csv
