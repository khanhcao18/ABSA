"""Verify reconstruction metadata and the saved SVM label/decision contract."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from experiments.exp02_aspect_complexity.compare_train_only_svm import (
    compare_svm_rows,
    predict_svm,
    validate_bundle,
)
from experiments.exp02_aspect_complexity.evaluation import METRICS, sha256


class Vectorizer:
    def __init__(self):
        self.batch_sizes = []

    def transform(self, texts):
        self.batch_sizes.append(len(texts))
        return np.ones((len(texts), 1))


class SavedDecisions:
    def __init__(self, invalid=False):
        self.invalid = invalid
        self.estimators_ = [
            SimpleNamespace(decision_function=lambda x: np.ones(len(x))) for _ in range(10)
        ]

    def predict(self, features):
        row = np.zeros(20, dtype=int)
        row[0] = 1
        row[10:14] = [0, 2, 1, -1]  # Original Neutral, Positive, Negative, unresolved.
        if self.invalid:
            row[10] = 99
        return np.tile(row, (len(features), 1))

    def predict_proba(self, features):
        raise AssertionError("Probability argmax must never replace SVC.predict")

    def fit(self, *args, **kwargs):
        raise AssertionError("Reusing a checkpoint must never retrain")


def test_predict_preserves_saved_decisions_and_unmasked_sentiment_labels():
    vectorizer = Vectorizer()
    pc, ps, margins = predict_svm(SavedDecisions(), vectorizer, ["sản phẩm tốt"] * 5, batch_size=2)
    assert vectorizer.batch_sizes == [2, 2, 1]
    assert pc.shape == ps.shape == margins.shape == (5, 10)
    assert pc[0].tolist() == [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    assert ps[0, :4].tolist() == [2, 0, 1, -1]
    # The absent second aspect still has raw SC=Positive. Margins are deliberately
    # inconsistent with saved ACD decisions to catch a margin-threshold substitution.
    assert pc[0, 1] == 0 and ps[0, 1] == 0 and margins[0, 1] == 1


def test_predict_rejects_unknown_sentiment_and_invalid_batch_size():
    with pytest.raises(ValueError, match="output label"):
        predict_svm(SavedDecisions(invalid=True), Vectorizer(), ["review"], 1)
    with pytest.raises(ValueError, match="positive batch"):
        predict_svm(SavedDecisions(), Vectorizer(), ["review"], 0)


def test_original_new_svm_change_has_explicit_sign_and_same_population():
    old = [dict(group="A", samples=2, **{f"{m}_pct": 80.0 for m in METRICS})]
    new = [dict(group="A", samples=2, **{f"{m}_pct": 60.0 for m in METRICS})]
    row = compare_svm_rows(old, new)[0]
    for metric in METRICS:
        assert row[f"{metric}_original_pct"] == 80
        assert row[f"{metric}_train_only_pct"] == 60
        assert row[f"{metric}_change_pp"] == -20
    new[0]["samples"] = 3
    with pytest.raises(ValueError, match="populations differ"):
        compare_svm_rows(old, new)


def test_bundle_provenance_and_recorded_training_hashes(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    files = {}
    for name in ["ML_Model", "vectorizer_for_ML"]:
        (bundle / name).write_bytes(b"fixture artifact")
        files[name] = sha256(bundle / name)
    pd.DataFrame({"comment": ["review"], "label": ["{BATTERY#Positive};"]}).to_csv(
        tmp_path / "train.csv", index=False
    )
    metadata = dict(
        origin="reconstructed_train_only",
        hashes=files,
        datasets=dict(train=dict(path="train.csv", rows=1, sha256=sha256(tmp_path / "train.csv"))),
    )
    path = bundle / "metadata.json"
    path.write_text(json.dumps(metadata))
    validate_bundle(tmp_path, bundle)
    with (tmp_path / "train.csv").open("a") as stream:
        stream.write("changed\n")
    with pytest.raises(ValueError, match="recorded train data changed"):
        validate_bundle(tmp_path, bundle)
    metadata["origin"] = "original_project_artifacts"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Train-only SVM"):
        validate_bundle(tmp_path, bundle)
