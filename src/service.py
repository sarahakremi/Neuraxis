"""Prediction service shared by the API and the batch scoring script."""
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.data import validate_features
from src.registry import load_model

DISCLAIMER = "Decision support only: the final diagnosis belongs to the physician."


class InvalidInputError(ValueError):
    pass


class PredictionService:
    def __init__(self, models_dir=None):
        models_dir = Path(models_dir or load_config()["paths"]["models_dir"])
        prod = models_dir / "production"
        if not (prod / "model.joblib").exists():
            raise FileNotFoundError("no production model: run `make pipeline` first")
        self.model, self.meta = load_model(prod)
        self.features = self.meta["features"]
        self.decision = self.meta["decision"]
        self.ref = self.meta["reference_stats"]

    @property
    def version(self):
        return self.meta["version"]

    def _out_of_range(self, row):
        return [f for f in self.features if row[f] < self.ref["min"][f] or row[f] > self.ref["max"][f]]

    def predict(self, records, mode="balanced"):
        """records: list of dicts (or a DataFrame) with the 30 features.
        mode: "balanced" (threshold 0.5) or "screening" (threshold chosen on validation, DSO3)."""
        if mode not in ("balanced", "screening"):
            raise InvalidInputError("mode must be 'balanced' or 'screening'")
        X = pd.DataFrame(records) if not isinstance(records, pd.DataFrame) else records.copy()
        problems = validate_features(X, self.features)
        if problems:
            raise InvalidInputError("; ".join(problems))
        X = X[self.features].astype(float)
        proba = self.model.predict_proba_malignant(X.values)
        thr = self.decision["balanced_threshold"] if mode == "balanced" else self.decision["screening_threshold"]
        low, high = self.decision["uncertainty_zone"]
        results = []
        for (_, row), p in zip(X.iterrows(), proba):
            malignant = bool(p >= thr)
            uncertain = bool(low < p < high)
            if uncertain:
                advice = "uncertain case: to be reviewed by the cytopathologist"
            elif malignant:
                advice = "suspicious: priority review by the cytopathologist"
            else:
                advice = "standard review"
            results.append({
                "probability_malignant": round(float(p), 4),
                "prediction": int(malignant),
                "label": "malignant" if malignant else "benign",
                "uncertain": uncertain,
                "advice": advice,
                "mode": mode,
                "threshold": thr,
                "out_of_range_features": self._out_of_range(row),
                "model_version": self.version,
                "disclaimer": DISCLAIMER,
            })
        return results
