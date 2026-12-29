"""Step 3 - Training: validate data, train the final model on several runs, save the candidate.

Run:  python -m src.train
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from src.config import load_config
from src.data import load_wdbc, split, validate_training_data
from src.model import build_model
from src.registry import new_version, save_model

warnings.filterwarnings("ignore")


def metrics(y_true, proba, threshold, zone):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    unsure = (proba > zone[0]) & (proba < zone[1])
    return {"accuracy": (tp + tn) / len(y_true), "recall": tp / (tp + fn), "specificity": tn / (tn + fp),
            "false_negatives": int(fn), "false_positives": int(fp), "uncertain_rate": float(unsure.mean())}


def screening_threshold(model, X_va, y_va, target):
    """Highest threshold with a recall >= target on the VALIDATION set (DSO3, screening mode)."""
    p = model.predict_proba_malignant(X_va)
    ok = [t for t in np.round(np.arange(0.05, 0.951, 0.01), 2)
          if ((p >= t) & (y_va == 1)).sum() / (y_va == 1).sum() >= target]
    return float(max(ok)) if ok else 0.05


def log_to_mlflow(cfg, metadata, model):
    try:
        import mlflow
    except ImportError:
        print("[train] MLflow not installed -> skipping experiment tracking")
        return
    mlflow.set_experiment(cfg["project"])
    with mlflow.start_run(run_name=metadata["version"]):
        mlflow.log_params({k: str(v) for k, v in cfg["model"].items()})
        for k, v in metadata["metrics"].items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(k, v)
        mlflow.log_dict(metadata["metrics"], "metrics.json")
    print("[train] run logged to MLflow")


def main(config_path=None):
    cfg = load_config(config_path)
    t0 = time.time()

    # 1. data (protocol A: fixed 70/15/15 split)
    X, y = load_wdbc()
    validate_training_data(X, y)
    X_tr, X_va, X_te, y_tr, y_va, y_te = split(X.values, y.values, cfg["data"]["test_size"],
                                                cfg["data"]["val_size"], cfg["seed"])
    print(f"[train] data OK: train={len(y_tr)}  validation={len(y_va)}  test={len(y_te)}")

    # 2. train the final model on several initial weights (robustness of the metrics)
    zone, dec = cfg["decision"]["uncertainty_zone"], cfg["decision"]
    runs, models = [], []
    for run in range(cfg["evaluation"]["n_runs"]):
        model = build_model(cfg["model"], seed=run).fit(X_tr, y_tr, X_va, y_va)
        p_te = model.predict_proba_malignant(X_te)
        thr_s = screening_threshold(model, X_va, y_va, dec["screening_target_recall"])
        bal = metrics(y_te, p_te, dec["threshold"], zone)
        scr = metrics(y_te, p_te, thr_s, zone)
        runs.append({**bal, "screening_threshold": thr_s, "screening_recall": scr["recall"],
                     "screening_accuracy": scr["accuracy"]})
        models.append(model)
        print(f"[train] run {run}: accuracy={bal['accuracy']:.4f} recall={bal['recall']:.4f} "
              f"screening recall={scr['recall']:.4f}")

    keys = ["accuracy", "recall", "specificity", "false_negatives", "false_positives", "uncertain_rate",
            "screening_threshold", "screening_recall", "screening_accuracy"]
    mean = {k: round(float(np.mean([r[k] for r in runs])), 4) for k in keys}
    print(f"[train] mean over {len(runs)} runs: accuracy={mean['accuracy']} recall={mean['recall']} "
          f"screening recall={mean['screening_recall']}")

    # 3. the candidate is the model of run 0 (fixed seed, no cherry-picking)
    model = models[0]
    metadata = {
        "version": new_version(),
        "model": "log + StandardScaler + ensemble of 3 ANNs (15 neurons, sigmoid, SGD) + prudence rule",
        "params": cfg["model"],
        "features": list(X.columns),
        "decision": {"balanced_threshold": dec["threshold"],
                     "screening_threshold": runs[0]["screening_threshold"],
                     "uncertainty_zone": zone},
        "metrics": mean,
        "metrics_run0": {k: round(float(v), 4) for k, v in runs[0].items()},
        "n_runs": len(runs),
        "reference_stats": {
            "mean": dict(zip(X.columns, np.round(X_tr.mean(0), 6))),
            "std": dict(zip(X.columns, np.round(X_tr.std(0, ddof=1), 6))),
            "min": dict(zip(X.columns, np.round(X_tr.min(0), 6))),
            "max": dict(zip(X.columns, np.round(X_tr.max(0), 6))),
        },
        "training_time_s": round(time.time() - t0, 1),
    }
    metadata["reference_stats"] = {k: {f: float(v) for f, v in d.items()}
                                   for k, d in metadata["reference_stats"].items()}

    models_dir = Path(cfg["paths"]["models_dir"])
    save_model(model, metadata, models_dir / "candidate")
    reports = Path(cfg["paths"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    with open(reports / "train_report.json", "w") as f:
        json.dump({k: metadata[k] for k in ("version", "metrics", "metrics_run0", "decision", "training_time_s")},
                  f, indent=2)
    log_to_mlflow(cfg, metadata, model)
    print(f"[train] candidate {metadata['version']} saved in {models_dir / 'candidate'}")
    return metadata


if __name__ == "__main__":
    main()
