"""Step 1 - Data ingestion and validation."""
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


class DataValidationError(Exception):
    """Raised when the data does not respect the expected schema."""


def load_wdbc():
    """Load WDBC (569 samples, 30 features). Target: 1 = malignant, 0 = benign."""
    raw = load_breast_cancer()
    X = pd.DataFrame(raw.data, columns=[c.replace(" ", "_") for c in raw.feature_names])
    y = pd.Series(np.where(raw.target == 0, 1, 0), name="malignant")
    return X, y


def feature_names():
    return [c.replace(" ", "_") for c in load_breast_cancer().feature_names]


def validate_features(X, expected_columns=None):
    """Check the schema of the input features. Returns a list of problems (empty = OK)."""
    expected_columns = expected_columns or feature_names()
    problems = []
    missing = [c for c in expected_columns if c not in X.columns]
    if missing:
        problems.append(f"missing columns: {missing}")
        return problems
    Xc = X[expected_columns]
    non_numeric = [c for c in expected_columns if not pd.api.types.is_numeric_dtype(Xc[c])]
    if non_numeric:
        problems.append(f"non-numeric columns: {non_numeric}")
        return problems
    if Xc.isna().any().any():
        problems.append(f"missing values in: {list(Xc.columns[Xc.isna().any()])}")
    if (Xc < 0).any().any():
        problems.append(f"negative values in: {list(Xc.columns[(Xc < 0).any()])}")
    return problems


def validate_training_data(X, y):
    problems = validate_features(X)
    if len(X) != len(y):
        problems.append("X and y have different lengths")
    if set(pd.unique(y)) != {0, 1}:
        problems.append("the target must contain both classes 0 and 1")
    if X.duplicated().sum() > 0:
        problems.append(f"{X.duplicated().sum()} duplicated rows")
    if problems:
        raise DataValidationError("; ".join(problems))
    return True


def split(X, y, test_size, val_size, seed):
    """Protocol A of the project: train / validation / test (stratified, fixed seed)."""
    X_tv, X_te, y_tv, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tv, y_tv, test_size=val_size / (1 - test_size),
                                              stratify=y_tv, random_state=seed)
    return X_tr, X_va, X_te, y_tr, y_va, y_te
