import numpy as np
import pytest

from src.data import DataValidationError, load_wdbc, validate_features, validate_training_data


def test_wdbc_shape_and_target():
    X, y = load_wdbc()
    assert X.shape == (569, 30)
    assert set(y.unique()) == {0, 1}
    assert y.sum() == 212            # malignant = 1


def test_training_data_is_valid():
    X, y = load_wdbc()
    assert validate_training_data(X, y)


def test_validation_detects_problems():
    X, y = load_wdbc()
    bad = X.copy()
    bad.iloc[0, 0] = np.nan
    bad.iloc[1, 1] = -5
    problems = validate_features(bad)
    assert any("missing values" in p for p in problems)
    assert any("negative" in p for p in problems)
    assert validate_features(X.drop(columns=["mean_radius"]))     # missing column
    with pytest.raises(DataValidationError):
        validate_training_data(bad, y)
