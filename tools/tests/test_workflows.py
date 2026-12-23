"""Real predictions and failure cases across independent model and CSV pipelines."""

import json
import unicodedata
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
import torch

from absa.app.analysis_tools import (
    comparison_rows,
    distribution_frame,
    export_records,
    export_single,
    process_batch,
    read_batch_csv,
)
from absa.app.main import build_app, infer_single_comment, model_settings
from absa.app.performance import REPORTED_RESULTS, performance_plot
from absa.app.ui_sections import batch_callback, refresh_availability
from absa.cli.train_svm import train
from absa.core.evaluation import parse_label
from absa.core.inference import (
    ASPECT_LABELS,
    MODELS,
    NEURAL_MODELS,
    InferenceError,
    _load_model,
    canonical_model,
    model_status,
    predict,
)
from absa.core.preprocessing import preprocess_attention, preprocess_neural_original, preprocess_svm
from absa.models.svm import ROOT, artifact_dir, load_svm

REVIEWS = [
    "Camera chụp rất đẹp nhưng pin tụt nhanh và giá hơi cao.",
    "Pin dùng cả ngày, máy chạy mượt và màn hình sắc nét.",
    "Camera không đẹp, máy không mượt nhưng pin không yếu.",
]


@pytest.fixture(autouse=True, scope="module")
def single_thread_for_small_models():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.mark.parametrize("key", MODELS)
@pytest.mark.parametrize("review", REVIEWS)
def test_real_single_review_schema_absence_and_probabilities(key, review):
    result = predict(review, key)
    assert result.model == key
    assert len(result.aspects) == 10
    assert {row["aspect"] for row in result.aspects} == set(ASPECT_LABELS)
    assert result.elapsed > 0
    assert result.normalized_text
    for row in result.aspects:
        assert isinstance(row["detected"], bool)
        if not row["detected"]:
            assert row["sentiment"] is None
            assert row["sentiment_score"] is None
        else:
            assert row["sentiment"] in (None, "Positive", "Negative", "Neutral")
        for field in ("aspect_score", "sentiment_score"):
            assert row[field] is None or 0 <= row[field] <= 1
        if key == "SVM":
            assert 0 <= row["aspect_score"] <= 1
            if row["detected"] and row["sentiment"] is not None:
                assert 0 <= row["sentiment_score"] <= 1
    if "không" in review:
        assert "không" in result.normalized_text


def test_source_pipelines_have_intentional_differences_and_normalize_unicode():
    text = "Camera đẹp, pin 5000 ko yếu! 😀"
    for transform in (preprocess_attention, preprocess_neural_original, preprocess_svm):
        assert transform(text) == transform(unicodedata.normalize("NFD", text))
    assert "5000" not in preprocess_svm(text)
    assert "5000" in preprocess_neural_original(text)
    assert "không" in preprocess_attention(text)
    assert "ko" in preprocess_neural_original(text)


@pytest.mark.parametrize("key", NEURAL_MODELS)
def test_long_real_reviews_report_actual_truncation(key):
    result = predict("Camera đẹp nhưng pin yếu. " * 30, key)
    assert result.truncated and result.token_count > 128


def test_corrupt_neural_outputs_fail_without_nan_scores():
    model, _, _, _ = _load_model("LSTM Raw")
    with patch.object(
        model,
        "forward",
        return_value={
            "aspect_scores": torch.full((1, 10), float("nan")),
            "sentiment_scores": torch.zeros(1, 10, 3),
        },
    ):
        with pytest.raises(InferenceError, match="không hữu hạn"):
            predict(REVIEWS[0], "LSTM Raw")


@pytest.mark.parametrize("key", MODELS)
@pytest.mark.parametrize("review", ["", " \n", "123😀!", "a" * 5001])
def test_each_model_rejects_bad_input(key, review):
    with pytest.raises(ValueError):
        predict(review, key)


def test_actual_svm_configuration_integrity_and_no_tokenizer_dependency():
    model, vectorizer, metadata = load_svm(str(artifact_dir()))
    assert model.n_features_in_ == len(vectorizer.vocabulary_) <= 10000
    assert len(model.estimators_) == 20
    assert all(
        (e.C, e.gamma, e.kernel, e.probability) == (10, 0.01, "rbf", True)
        for e in model.estimators_
    )
    assert metadata["origin"] == "reconstructed_train_only"
    assert metadata["probability_method"] == "libsvm_platt_cv5"
    with patch(
        "absa.core.inference.get_tokenizer", side_effect=AssertionError("SVM called tokenizer")
    ):
        result = predict(REVIEWS[0], "SVM")
    assert result.token_count is None and result.threshold is None


def test_svm_missing_artifacts_are_unavailable(monkeypatch, tmp_path):
    monkeypatch.setenv("ABSA_SVM_DIR", str(tmp_path))
    with pytest.raises(InferenceError):
        predict(REVIEWS[0], "SVM")
    row = model_status()[0]
    assert not row["available"] and "Thiếu" in row["reason"]


def test_svm_hash_rejected_before_unpickling(tmp_path):

    source = ROOT / "data/artifacts/svm"
    (tmp_path / "metadata.json").write_text((source / "metadata.json").read_text())
    (tmp_path / "ML_Model").write_bytes(b"invalid artifact")
    with patch(
        "absa.models.svm.pickle.loads", side_effect=AssertionError("Must validate hash first")
    ):
        with pytest.raises(ValueError, match="toàn vẹn"):
            load_svm(str(tmp_path))


def test_single_ui_uses_evaluated_svm_margins_and_exports():
    _, status, rows, details, original = infer_single_comment(REVIEWS[0], "SVM")
    assert "biên phân lớp" in status
    assert details["model"] == "SVM"
    assert rows and all(row[2] is None and row[3] is None for row in rows)
    assert details["score_method"] == "signed_svc_decision_margin"
    assert details["threshold"] == 0.12479898396631281
    path = export_single(details, original, "json")
    saved = json.loads(Path(path).read_text())
    assert len(saved) == 10 and saved[0]["review"] == REVIEWS[0]
    assert not model_settings("SVM")[1].interactive


def test_real_batch_preserves_blank_errors_all_models_and_distribution(tmp_path):
    path = tmp_path / "reviews.csv"
    pd.DataFrame({"comment": [REVIEWS[0], "", REVIEWS[2]]}).to_csv(
        path, index=False, encoding="utf-8-sig"
    )
    records = process_batch(str(path), "comment", list(MODELS))
    assert len(records) == 2 * 5 * 10 + 5
    assert {r["model"] for r in records} == set(MODELS)
    assert len([r for r in records if r["review_id"] == 2 and r["error"]]) == 5
    assert all(not r["error"] for r in records if r["review_id"] != 2)
    counted = distribution_frame(records)
    assert counted["count"].sum() == sum(bool(r.get("detected")) for r in records)
    exported = pd.read_csv(export_records(records), keep_default_na=False)
    assert len(exported) == len(records)
    svm_scores = exported.loc[(exported.model == "SVM") & (exported.error == ""), "aspect_score"]
    assert (svm_scores == "").all()
    svm_margins = exported.loc[(exported.model == "SVM") & (exported.error == ""), "aspect_margin"]
    assert pd.to_numeric(svm_margins).notna().all()
    decoded = json.loads(Path(export_records(records, "json")).read_text())
    assert len(decoded) == len(records)
    rows = comparison_rows(records)
    assert all(len(row) == 6 for row in rows)


@pytest.mark.parametrize(
    "content,column,match",
    [
        ("other\nhello\n", "comment", "thiếu cột"),
        ("comment\n", "comment", "không có"),
        ("comment\n" + "Pin tốt\n" * 101, "comment", "100"),
        ("", "comment", "Không đọc"),
    ],
)
def test_invalid_csv_clears_previous_results(tmp_path, content, column, match):
    path = tmp_path / "bad.csv"
    path.write_text(content)
    with pytest.raises(ValueError, match=match):
        read_batch_csv(path, column)
    rows, status, _, state = batch_callback(str(path), column, ["SVM"])
    assert rows == [] and state == [] and match in status


def test_invalid_model_selection_and_non_csv(tmp_path):
    path = tmp_path / "review.txt"
    path.write_text("comment\nPin tốt\n")
    with pytest.raises(ValueError, match=".csv"):
        read_batch_csv(path)
    with pytest.raises(ValueError, match="ít nhất"):
        process_batch(path, "comment", [])
    with pytest.raises(ValueError):
        canonical_model(["SVM"])


def test_export_protects_spreadsheets_without_changing_json():
    records = [{"review": '=HYPERLINK("example")', "model": "SVM", "sentiment_score": None}]
    csv = pd.read_csv(export_records(records), keep_default_na=False)
    assert csv.review[0].startswith("'=")
    assert json.loads(Path(export_records(records, "json")).read_text())[0]["review"].startswith(
        "="
    )
    assert export_records([]) is None


def test_neutral_is_distinct_from_absent_and_conflicting_gold_labels_fail():
    cats, sentiments = parse_label("{CAMERA#Neutral};{OTHERS};")
    assert cats[1] == 1 and sentiments[1] == 2
    assert cats[0] == 0 and sentiments[0] == -1
    with pytest.raises(ValueError, match="mâu thuẫn"):
        parse_label("{CAMERA#Positive};{CAMERA#Negative};")


def test_served_run_scores_and_verified_availability():
    assert REPORTED_RESULTS[-1] == ["Joint Model w/o Share", 87.9, 78.56, 76.96]
    assert len(performance_plot().data) == 3
    dropdown, group, table, _, slider, custom = refresh_availability("Joint Model Share")
    assert not slider.interactive and custom.value is False
    assert dropdown.interactive and len(group.value) == 5
    assert len(table) == 5 and all(row[1] == "Khả dụng" for row in table)


def test_reconstructed_svm_fits_training_vocabulary_only_and_saves_reloadable_bundle(tmp_path):
    # Real labelled reviews; a held-out token verifies that no test text is fitted.
    root = Path(__file__).resolve().parents[2]
    frame = pd.read_csv(root / "data/datasets/UIT-ViSFD/Train.csv").head(400)
    train_csv = tmp_path / "train.csv"
    frame.to_csv(train_csv, index=False)
    test_csv = tmp_path / "test.csv"
    heldout = frame.tail(2).copy()
    heldout["comment"] = heldout.comment + " zzheldoutonlytoken"
    heldout.to_csv(test_csv, index=False)
    output = tmp_path / "bundle"
    metadata = train(train_csv, output, test_csv)
    model, vectorizer, _ = load_svm(str(output))
    assert "zzheldoutonlytoken" not in vectorizer.vocabulary_
    assert len(model.estimators_) == 20
    assert metadata["origin"] == "reconstructed_train_only"
    assert metadata["datasets"]["train"]["rows"] == 400
    assert "test" in metadata["evaluation"]
    with pytest.raises(ValueError, match="đã có"):
        train(train_csv, output)


def test_application_config_keeps_old_design_and_exposes_new_workflows():
    app = build_app()
    names = {d["api_name"] for d in app.config["dependencies"]}
    assert {"analyze", "compare", "batch", "export_batch", "export_single", "model_status"} <= names
    assert app.config["title"] == "ABSA Studio · Phân tích đánh giá"
