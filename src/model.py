"""Step 2 - Final model: log + standardization + ensemble of ANNs with the prudence rule.

Each ANN (MLPClassifier, SGD) is trained epoch by epoch and keeps the weights with the
lowest VALIDATION LOSS (early stopping like MATLAB, which allowed us to reproduce the article).
"""
import copy
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def _log_loss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def train_ann(X_tr, y_tr, X_va, y_va, seed, cfg):
    ann = MLPClassifier(hidden_layer_sizes=tuple(cfg["hidden_layer_sizes"]), activation=cfg["activation"],
                        solver="sgd", learning_rate_init=cfg["learning_rate_init"], alpha=cfg["alpha"],
                        max_iter=1, warm_start=True, random_state=seed)
    best_loss, best_ann, bad = np.inf, None, 0
    for _ in range(cfg["max_epochs"]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            ann.fit(X_tr, y_tr)
        loss = _log_loss(y_va, ann.predict_proba(X_va)[:, 1])
        if loss < best_loss - 1e-5:
            best_loss, best_ann, bad = loss, copy.deepcopy(ann), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    return best_ann


class EnsembleANN:
    """log(1+x) -> StandardScaler -> n ANNs -> prudence rule (max) or mean."""

    def __init__(self, cfg, seed=0):
        self.cfg, self.seed = cfg, seed
        self.scaler, self.anns = None, []

    def _prep(self, X):
        X = np.asarray(X, dtype=float)
        return np.log1p(X) if self.cfg.get("log_transform", True) else X

    def fit(self, X_tr, y_tr, X_va, y_va):
        y_tr, y_va = np.asarray(y_tr), np.asarray(y_va)
        self.scaler = StandardScaler().fit(self._prep(X_tr))
        A, V = self.scaler.transform(self._prep(X_tr)), self.scaler.transform(self._prep(X_va))
        self.anns = [train_ann(A, y_tr, V, y_va, seed=self.seed * 100 + e, cfg=self.cfg)
                     for e in range(self.cfg["n_ann"])]
        return self

    def predict_proba_malignant(self, X):
        Z = self.scaler.transform(self._prep(X))
        P = np.array([a.predict_proba(Z)[:, 1] for a in self.anns])
        return P.max(0) if self.cfg.get("rule", "max") == "max" else P.mean(0)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba_malignant(X) >= threshold).astype(int)


def build_model(model_cfg, seed):
    return EnsembleANN(model_cfg, seed)
