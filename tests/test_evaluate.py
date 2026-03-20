import sys
import os
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.evaluate import compute_metrics


def get_dummy_model():
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(200, 5), columns=[f"f{i}" for i in range(5)])
    y = pd.Series(np.random.randint(0, 2, 200))
    model = LogisticRegression(max_iter=200)
    model.fit(X, y)
    return model, X, y


def test_all_metric_keys_present():
    model, X, y = get_dummy_model()
    result = compute_metrics(model, X, y)
    for k in ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC"]:
        assert k in result


def test_metrics_in_range():
    model, X, y = get_dummy_model()
    result = compute_metrics(model, X, y)
    for k in ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC"]:
        assert 0.0 <= result[k] <= 1.0, f"{k} out of range"


def test_metrics_are_floats():
    model, X, y = get_dummy_model()
    result = compute_metrics(model, X, y)
    for k in ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC"]:
        assert isinstance(result[k], float)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])