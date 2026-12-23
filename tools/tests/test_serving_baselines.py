"""The web must reproduce the evaluated checkpoints, inputs and Dev decisions."""

import copy
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from absa.app.analysis_tools import compare_records, prediction_records
from absa.app.main import infer_single_comment, model_settings
from absa.core import serving
from absa.core.evaluation import SENTIMENT_INDEX
from absa.paths import ROOT
from absa.training.data import transform_for

SOURCE = ROOT / serving.MANIFEST["source_evaluation"]


@pytest.mark.parametrize("key", serving.MODELS)
def test_web_predictions_match_saved_test_predictions_and_precise_dev_thresholds(key):
    record = serving.MANIFEST["models"][key]
    slug = {
        "SVM": "svm",
        "LSTM Raw": "lstm_raw",
        "LSTM + Attention": "lstm_attention",
        "Joint Model Share": "joint_share",
        "Joint Model w/o Share": "joint_without_share",
    }[key]
    protocol = json.loads((SOURCE / "protocol.json").read_text())
    frame = pd.read_csv(
        (ROOT / protocol["test_protocol"]).parent / "clean_test.csv", keep_default_na=False
    )
    threshold = json.loads((SOURCE / "thresholds.json").read_text())["selections"][
        record["evaluation_model"]
    ]["threshold"]
    with np.load(SOURCE / f"{slug}.npz", allow_pickle=False) as saved:
        # Include a real case close to the decision boundary, not only easy examples.
        boundary = np.unravel_index(
            np.abs(saved["aspect_scores"] - threshold).argmin(), saved["aspect_scores"].shape
        )[0]
        indices = sorted({0, 1, 7, 31, 100, 500, 1000, 1500, 2000, 2216, int(boundary)})
        for i in indices:
            text = frame.comment.iloc[i]
            result = serving.predict(text, key)
            assert result.threshold == threshold
            assert result.normalized_text == transform_for(key)(text)
            assert len(result.aspects) == 10
            for j, row in enumerate(result.aspects):
                assert row["detected"] == bool(saved["predicted_aspects"][i, j])
                raw = int(saved["raw_sentiments"][i, j])
                expected = list(SENTIMENT_INDEX)[raw] if row["detected"] and raw >= 0 else None
                assert row["sentiment"] == expected
                if key == "SVM":
                    assert row["aspect_score"] is None and row["sentiment_score"] is None
                    assert row["aspect_margin"] == pytest.approx(
                        saved["aspect_scores"][i, j], abs=5e-6
                    )
                else:
                    assert row["aspect_score"] == pytest.approx(
                        saved["aspect_scores"][i, j], abs=5e-6
                    )
    predictor = serving._load_predictor(key)
    if key != "SVM":
        assert predictor.metadata["epoch"] == record["epoch"]
        assert predictor.config["padding_semantics"] == "masked-v2"
        assert predictor.inputs(["Camera đẹp nhưng pin yếu."])["input_ids"].shape == (1, 128)


def test_ui_does_not_replace_dev_threshold_with_a_rounded_slider_default():
    with patch("absa.app.main.predict", side_effect=serving.InferenceError("stop")) as called:
        infer_single_comment("Pin tốt", "Joint Model Share", 0.5, False)
        called.assert_called_once_with("Pin tốt", "Joint Model Share", None)
    with patch("absa.app.main.predict", side_effect=serving.InferenceError("stop")) as called:
        infer_single_comment("Pin tốt", "Joint Model Share", 0.5, True)
        called.assert_called_once_with("Pin tốt", "Joint Model Share", 0.5)
    assert model_settings("LSTM Raw")[1].interactive is False
    assert model_settings("SVM")[2].interactive is False


def test_svm_uses_frozen_margin_boundary_and_exports_the_margin():
    result = serving.predict("Camera đẹp nhưng pin yếu.", "SVM")
    for row in result.aspects:
        assert row["detected"] == (row["aspect_margin"] >= result.threshold)
    exported = prediction_records(result, "Camera đẹp nhưng pin yếu.")
    assert all(r["aspect_margin"] is not None for r in exported)
    assert all(r["aspect_score"] is None for r in exported)
    with pytest.raises(ValueError, match="Dev"):
        serving.predict("Pin tốt", "SVM", 0.4)


def test_batch_and_comparison_use_served_dev_defaults():
    records = compare_records("Camera đẹp nhưng pin yếu.")
    assert len(records) == 50 and all(not r["error"] for r in records)
    for row in records:
        assert row["threshold"] == serving.MODELS[row["model"]].threshold


@pytest.mark.parametrize("failure", ["missing", "hash"])
def test_missing_or_changed_evaluated_artifact_never_falls_back_to_legacy(
    tmp_path, monkeypatch, failure
):
    key = "LSTM Raw"
    manifest = copy.deepcopy(serving.MANIFEST)
    manifest["pipeline_hashes"] = {}
    manifest["models"][key]["run"] = "fixture"
    manifest["models"][key]["files"] = {"best.pt": "0" * 64}
    if failure == "hash":
        (tmp_path / "fixture").mkdir()
        (tmp_path / "fixture/best.pt").write_bytes(b"changed")
    serving._load_predictor.cache_clear()
    monkeypatch.setattr(serving, "ROOT", tmp_path)
    monkeypatch.setattr(serving, "MANIFEST", manifest)
    try:
        with pytest.raises(serving.InferenceError, match="Thiếu|không khớp"):
            serving.predict("Camera đẹp", key)
    finally:
        serving._load_predictor.cache_clear()


@pytest.mark.parametrize("text", [None, "", "123😀!", "a" * 5001])
def test_invalid_input_does_not_load_a_model(text):
    with patch.object(serving, "_load_predictor", side_effect=AssertionError("loaded")):
        with pytest.raises(ValueError):
            serving.predict(text)


def test_neural_long_input_uses_the_run_tokenizer_and_truncation():
    key = "LSTM + Attention"
    text = "Camera đẹp nhưng pin yếu! " * 80
    result = serving.predict(text, key)
    assert result.truncated and result.token_count > 128
    predictor = serving._load_predictor(key)
    assert result.token_count == len(predictor.tokenizer(transform_for(key)(text))["input_ids"])
