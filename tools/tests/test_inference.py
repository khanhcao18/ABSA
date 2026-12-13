"""Regression checks use shipped checkpoints; no network/tokenizer download needed."""

import importlib
from unittest.mock import patch

import pytest
import torch

from absa.core.inference import (
    NEURAL_MODELS,
    InferenceError,
    _load_model,
    predict,
    validate_request,
)


@pytest.mark.parametrize("text", [None, "", " \n ", "123 !!!", "😀", "a" * 5001])
def test_invalid_reviews_are_rejected_before_loading_resources(text):
    with patch("absa.core.inference.get_tokenizer") as tokenizer:
        with pytest.raises(ValueError):
            predict(text)
        tokenizer.assert_not_called()


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), -1, 0, 1, True, "0.4"])
def test_invalid_thresholds_are_rejected(threshold):
    with pytest.raises(ValueError):
        validate_request("Pin tốt", "CAE", threshold)


def test_unimplemented_model_is_rejected():
    with pytest.raises(ValueError):
        predict("Pin tốt", "Machine Learning based Model")


@pytest.mark.parametrize("key", NEURAL_MODELS)
def test_checkpoint_compatibility_and_threshold_behavior(key):
    model, module, device, vocab_size = _load_model(key)
    assert not model.training
    assert _load_model(key)[0] is model
    assert len(module.aspect2idx) == 10
    assert vocab_size in (64000, 64001)
    tokens = torch.tensor([[0, 15, 28, 92, 2] + [1] * 123], device=device)
    mask = tokens != 1
    kwargs = {} if key == "LSTM + Attention" else {"labels": None, "mask": mask}
    with torch.inference_mode():
        low = model(tokens, threshold=0.05, **kwargs)
        high = model(tokens, threshold=0.95, **kwargs)
    assert low["pred_category"].shape == (1, 10)
    assert low["sentiment_scores"].shape == (1, 10, 3)
    assert torch.isfinite(low["aspect_scores"]).all()
    assert torch.allclose(low["sentiment_scores"].sum(dim=-1), torch.ones(1, 10, device=device))
    assert (high["pred_category"] <= low["pred_category"]).all()
    assert (low["pred_sentiment"][low["pred_category"] == 0] == -1).all()
    assert torch.equal(low["aspect_scores"], high["aspect_scores"])


def test_missing_checkpoint_gives_actionable_error(monkeypatch, tmp_path):
    _load_model.cache_clear()
    monkeypatch.setenv("ABSA_MODEL_DIR", str(tmp_path))
    with pytest.raises(InferenceError, match="CAE_checkpoint41.pth"):
        _load_model("CAE")


def test_network_modules_import_without_loading_tokenizer_or_checkpoint():
    with (
        patch("torch.load", side_effect=AssertionError("Eager checkpoint load")),
        patch(
            "transformers.AutoTokenizer.from_pretrained",
            side_effect=AssertionError("Eager tokenizer load"),
        ),
    ):
        for spec in NEURAL_MODELS.values():
            importlib.reload(importlib.import_module(spec.module))
