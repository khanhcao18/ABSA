"""Verify real class probabilities, legacy compatibility and probability failures."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from absa.cli.train_svm import train
from absa.core.inference import InferenceError, predict
from absa.core.preprocessing import preprocess_svm
from absa.models.svm import ROOT, SENTIMENTS, artifact_dir, load_svm, predict_svm_with_scores

TEXT = "Camera chụp đẹp nhưng pin yếu và giá hơi cao."


def test_probabilities_match_the_actual_fitted_class_order_and_svc_decisions():
    model, vectorizer, metadata = load_svm(str(artifact_dir()))
    x = vectorizer.transform([preprocess_svm(TEXT)])
    decisions = model.predict(x)
    probabilities = model.predict_proba(x)
    result = predict(TEXT, "SVM")
    for i, row in enumerate(result.aspects):
        assert row["detected"] == bool(decisions[0, i])
        classes = model.estimators_[i].classes_.tolist()
        assert row["aspect_score"] == pytest.approx(probabilities[i][0, classes.index(1)])
        label = int(decisions[0, i + 10])
        if row["detected"] and label in SENTIMENTS:
            assert row["sentiment"] == SENTIMENTS[label]
            classes = model.estimators_[i + 10].classes_.tolist()
            assert row["sentiment_score"] == pytest.approx(
                probabilities[i + 10][0, classes.index(label)]
            )
        else:
            assert row["sentiment_score"] is None
    assert metadata["datasets"]["train"]["rows"] == 7786
    assert metadata["datasets"]["test"]["rows"] == 2224
    assert metadata["random_state"] == 42


def test_original_svm_can_still_be_selected_without_inventing_probabilities(monkeypatch):
    monkeypatch.setenv("ABSA_SVM_DIR", str(ROOT / "data/artifacts/svm"))
    model, _, metadata = load_svm(str(artifact_dir()))
    assert metadata["origin"] == "original_project_artifacts"
    assert not any(estimator.probability for estimator in model.estimators_)
    result = predict(TEXT, "SVM")
    assert result.score_method is None
    assert all(
        row["aspect_score"] is None and row["sentiment_score"] is None for row in result.aspects
    )


def test_nonfinite_probabilities_fail_instead_of_becoming_percentages():
    model, _, _ = load_svm(str(artifact_dir()))
    with patch.object(
        model.estimators_[0], "predict_proba", return_value=np.array([[np.nan, np.nan]])
    ):
        with pytest.raises(InferenceError, match="xác suất không hợp lệ"):
            predict(TEXT, "SVM")


def test_incorrect_probability_normalization_is_rejected():
    model, _, _ = load_svm(str(artifact_dir()))
    with patch.object(model.estimators_[0], "predict_proba", return_value=np.array([[0.2, 0.2]])):
        with pytest.raises(ValueError, match="xác suất không hợp lệ"):
            predict_svm_with_scores([TEXT])


def test_probability_training_rejects_inadequate_class_counts(tmp_path):
    frame = pd.read_csv(ROOT / "data/datasets/UIT-ViSFD/Train.csv").head(400)
    path = tmp_path / "small-train.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="5 mẫu"):
        train(path, tmp_path / "output", probability=True)
