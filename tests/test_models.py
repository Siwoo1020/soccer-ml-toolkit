import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
sys.path.append(str(SRC_PATH))

from soccer_ml.models import ShotOutcomeLogReg, ShotOutcomeRandomForest  # noqa: E402
from soccer_ml.evaluation import evaluate_classification  # noqa: E402


def make_dummy_data(n: int = 40):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 4))
    y = rng.integers(0, 2, size=n)
    return X, y


def test_logreg_end_to_end():
    X, y = make_dummy_data()
    model = ShotOutcomeLogReg().fit(X, y)

    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)

    metrics = evaluate_classification(y, y_pred, y_proba)
    assert "accuracy" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_random_forest_end_to_end():
    X, y = make_dummy_data()
    model = ShotOutcomeRandomForest().fit(X, y)

    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)

    metrics = evaluate_classification(y, y_pred, y_proba)
    assert "roc_auc" in metrics
    assert 0.0 <= metrics["roc_auc"] <= 1.0
