import unicodedata
from dataclasses import replace
from unittest.mock import patch

import gradio as gr

from absa.app.main import build_app, compare_models, infer_single_comment
from absa.core.inference import InferenceError, Prediction
from absa.core.legacy_data import preprocess_text


def test_preprocessing_unicode_and_whitespace():
    text = "Camera đẹp,\n pin 5000 tốt 😀"
    assert preprocess_text(text) == preprocess_text(unicodedata.normalize("NFD", text))
    assert "5000" in preprocess_text(text)
    assert "\n" not in preprocess_text(text)
    assert "😀" not in preprocess_text(text)
    assert preprocess_text(" \n!!!😀 ") == ""
    assert preprocess_text("đẹp,mượt") == preprocess_text("đẹp mượt")


def sample_result(truncated=False):
    return Prediction(
        "Joint Model Share",
        "camera đẹp",
        [
            {
                "aspect": "CAMERA",
                "label": "Camera",
                "detected": True,
                "aspect_score": 0.9,
                "sentiment": "Positive",
                "sentiment_label": "Tích cực",
                "sentiment_score": 0.8,
            }
        ],
        0.2,
        truncated,
        150 if truncated else 5,
        0.4,
    )


def test_ui_shows_scores_and_truncation_without_losing_input():
    with patch("absa.app.main.predict", return_value=sample_result(True)):
        summary, status, rows, details, original = infer_single_comment("Camera đẹp", "CAE")
    assert "Tích cực" in summary
    assert "128 token" in status
    assert rows == [["Camera", "Tích cực", 90.0, 80.0]]
    assert original == "Camera đẹp"
    assert details["truncated"]


def test_error_clears_stale_results_and_escapes_html():
    with patch(
        "absa.app.main.predict", side_effect=InferenceError("Lỗi <script>alert(1)</script>")
    ):
        summary, _, rows, details, original = infer_single_comment("Pin tốt")
    assert "<script>" not in summary
    assert rows == [] and details == {} and original == ""


def test_comparison_retains_successful_models_on_partial_failure():
    def independent_prediction(text, key):
        if key == "LSTM Raw":
            raise InferenceError("Thiếu checkpoint")
        return replace(sample_result(), model=key)

    with patch(
        "absa.app.analysis_tools.predict",
        side_effect=independent_prediction,
    ):
        rows, status = compare_models("Camera đẹp")
    assert len(rows) == 5
    assert "4/5" in status
    assert "Thiếu checkpoint" in rows[1][1]


def test_build_ui_without_starting_server_or_loading_models():
    with patch("absa.app.main.predict", side_effect=AssertionError("Eager inference")):
        app = build_app()
    assert isinstance(app, gr.Blocks)
    assert app.enable_queue
    assert app.config["title"] == "ABSA Studio · Phân tích đánh giá"
