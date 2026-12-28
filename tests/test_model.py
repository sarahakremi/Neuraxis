import numpy as np

from src.config import load_config
from src.data import load_wdbc, split
from src.model import build_model


def _small_model(**changes):
    cfg = load_config()
    return {**cfg["model"], "max_epochs": 200, **changes}, cfg


def test_ensemble_trains_and_predicts_probabilities():
    model_cfg, cfg = _small_model()
    X, y = load_wdbc()
    X_tr, X_va, X_te, y_tr, y_va, y_te = split(X.values, y.values, 0.15, 0.15, 42)
    model = build_model(model_cfg, seed=0).fit(X_tr, y_tr, X_va, y_va)
    assert len(model.anns) == model_cfg["n_ann"]
    proba = model.predict_proba_malignant(X_te)
    assert ((proba >= 0) & (proba <= 1)).all()
    assert (model.predict(X_te) == y_te).mean() > 0.9


def test_prudence_rule_is_more_cautious_than_mean():
    model_cfg, _ = _small_model()
    X, y = load_wdbc()
    X_tr, X_va, X_te, y_tr, y_va, y_te = split(X.values, y.values, 0.15, 0.15, 42)
    model = build_model(model_cfg, seed=1).fit(X_tr, y_tr, X_va, y_va)
    p_max = model.predict_proba_malignant(X_te)
    model.cfg = {**model.cfg, "rule": "mean"}
    p_mean = model.predict_proba_malignant(X_te)
    assert np.all(p_max >= p_mean - 1e-12)      # max of the ANNs >= their mean


def test_split_is_70_15_15():
    X, y = load_wdbc()
    X_tr, X_va, X_te, *_ = split(X.values, y.values, 0.15, 0.15, 42)
    assert (len(X_tr), len(X_va), len(X_te)) == (397, 86, 86)
