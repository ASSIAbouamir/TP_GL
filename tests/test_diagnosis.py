"""Le diagnostic doit dépendre du patient, avec les deux types de modèle."""

import numpy as np
import pytest

from core.dataset import ClinicalDataset
from core.model import ClinicalModel
from utils.processing import ClinicalPrediction


@pytest.fixture(scope="module", params=["rf", "lr"])
def trained(request):
    dataset = ClinicalDataset()
    dataset.generate_synthetic()
    X_train, X_test, y_train, y_test = dataset.split()
    model = ClinicalModel(model_type=request.param)
    model.train(X_train, y_train)
    return ClinicalPrediction(model.model), X_test, y_test


def test_clear_cases(trained):
    predictor, _, _ = trained
    assert predictor.diagnose(np.array([[45, 39.5, 10, 1]])) == "infecté"
    assert predictor.diagnose(np.array([[45, 36.5, 0, 0]])) == "sain"


def test_diagnose_agrees_with_the_model(trained):
    predictor, X_test, _ = trained
    expected = predictor.model.predict(X_test)
    actual = [predictor.diagnose(row) == "infecté" for row in X_test.to_numpy()]
    assert actual == [bool(value) for value in expected]


def test_synthetic_label_follows_the_documented_rule():
    df = ClinicalDataset(n_samples=200).generate_synthetic()
    rule = (df["temperature"] > 38) & (df["symptoms"] > 5)
    assert (df["target"] == rule.astype(int)).all()
