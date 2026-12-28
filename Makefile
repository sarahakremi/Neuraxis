# ===== Neuraxis MLOps pipeline =====
PYTHON ?= python

.PHONY: help install test train evaluate pipeline simulate predict monitor serve docker-build docker-run mlflow-ui clean

help:            ## show the commands
	@grep -E "^[a-z-]+:.*##" Makefile | sed "s/:.*##/ ->/"

install:         ## install the dependencies
	$(PYTHON) -m pip install -r requirements.txt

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

docker-run:      ## run the API container on port 8000
	docker run --rm -p 8000:8000 neuraxis-api

mlflow-ui:       ## open the MLflow tracking UI on http://127.0.0.1:5000
	mlflow ui

clean:           ## remove generated files
	rm -rf models reports mlruns .pytest_cache data/new_samples.csv data/drifted_samples.csv
