"""Padding invariance, masked attention, real gradients and checkpoint semantics."""

import importlib

import pytest
import torch

from absa.core.inference import NEURAL_MODELS, _load_model
from absa.models.padding import LEGACY_PADDING, MASKED_PADDING, masked_softmax
from training.models import forward, initialize_embeddings, make_model, seed_everything


def config_for(key, semantics=MASKED_PADDING):
    return dict(
        model=key,
        embedding_dim=16,
        hidden_dim=8,
        vocab_size=64,
        padding_semantics=semantics,
        pad_token_id=7,
    )


def inputs(length=12):
    # Deliberately unsorted lengths exercise packing/unpacking batch order.
    ids = torch.full((3, length), 7, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, tokens in enumerate([[0, 9, 2, 3, 4], [0, 5, 2], [0, 8, 9, 10, 11, 12, 13, 2]]):
        ids[i, : len(tokens)] = torch.tensor(tokens)
        mask[i, : len(tokens)] = 1
    return ids, mask


def labels_for(module):
    labels = torch.zeros(3, 20)
    labels[:, 10:] = -1
    labels[:, 0] = 1
    labels[:, 10] = module.sentiment2idx["Neutral"]
    labels[1, 9] = 1
    labels[1, 19] = module.sentiment2idx["Positive"]
    return labels


@pytest.mark.parametrize("key", NEURAL_MODELS)
def test_padding_amount_contents_and_batch_composition_do_not_change_outputs(key):
    seed_everything(42)
    model, module = make_model(config_for(key))
    model.eval()
    ids, mask = inputs()
    longer, longer_mask = inputs(128)
    changed = longer.clone()
    changed[~longer_mask.bool()] = 61
    labels = labels_for(module)
    with torch.inference_mode():
        short = forward(model, key, ids, mask, labels, 0.4)
        padded = forward(model, key, longer, longer_mask, labels, 0.4)
        altered = forward(model, key, changed, longer_mask, labels, 0.4)
        inferred = forward(model, key, ids, None, labels, 0.4)
        alone = forward(model, key, ids[1:2, :3], mask[1:2, :3], None, 0.4)
    for name in ["aspect_logits", "sentiment_logits", "aspect_scores", "sentiment_scores"]:
        for result in [padded, altered, inferred]:
            torch.testing.assert_close(short[name], result[name], atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(short[name][1:2], alone[name], atol=2e-6, rtol=2e-6)
    for name in ["pred_category", "pred_sentiment"]:
        assert torch.equal(short[name], padded[name])
        assert torch.equal(short[name], altered[name])
    for name in ["acd_loss", "sc_loss", "loss"]:
        torch.testing.assert_close(short[name], padded[name], atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(short[name], altered[name], atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("key", [k for k in NEURAL_MODELS if k != "LSTM Raw"])
def test_attention_excludes_every_padding_position(key, monkeypatch):
    seed_everything(42)
    model, _ = make_model(config_for(key))
    model.eval()
    module = importlib.import_module(NEURAL_MODELS[key].module)
    weights_seen = []

    def check_attention(logits, mask, dim=-1):
        weights = masked_softmax(logits, mask, dim)
        assert (weights.masked_select(~mask.bool().expand_as(weights)) == 0).all()
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones_like(weights.sum(dim=-1)))
        weights_seen.append(weights)
        return weights

    monkeypatch.setattr(module, "masked_softmax", check_attention)
    ids, mask = inputs(128)
    with torch.inference_mode():
        forward(model, key, ids, mask, None, 0.4)
    # Attention: one shared attention; Joint: ten aspects at each of two levels.
    assert len(weights_seen) == (1 if key == "LSTM + Attention" else 20)


@pytest.mark.parametrize("key", NEURAL_MODELS)
def test_masked_tokens_have_no_embedding_gradient_and_optimizer_preserves_zero_pad(key):
    seed_everything(42)
    model, module = make_model(config_for(key))
    embedding = model.embed if key == "LSTM + Attention" else model.word_embedder
    assert embedding.padding_idx == 7
    assert torch.count_nonzero(embedding.weight[7]) == 0
    ids, mask = inputs()
    ids[0, ~mask[0].bool()] = 61
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=0.01)
    before = model.category_fcs[0][0].weight.detach().clone()
    output = forward(model, key, ids, mask, labels_for(module), 0.4)
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert torch.count_nonzero(embedding.weight.grad[7]) == 0
    assert torch.count_nonzero(embedding.weight.grad[61]) == 0
    assert embedding.weight.grad[9].abs().sum() > 0
    optimizer.step()
    assert torch.count_nonzero(embedding.weight[7]) == 0
    assert not torch.equal(before, model.category_fcs[0][0].weight)


@pytest.mark.parametrize("key", NEURAL_MODELS)
def test_checkpoint_roundtrip_preserves_version_outputs_and_baseline_parameter_shapes(
    key, tmp_path
):
    config = config_for(key)
    model, _ = make_model(config)
    legacy, _ = make_model(config_for(key, LEGACY_PADDING))
    assert {k: v.shape for k, v in model.state_dict().items()} == {
        k: v.shape for k, v in legacy.state_dict().items()
    }
    path = tmp_path / "best.pt"
    torch.save(dict(config=config, model_state_dict=model.state_dict()), path)
    saved = torch.load(path, weights_only=True, map_location="cpu")
    restored, _ = make_model(saved["config"])
    restored.load_state_dict(saved["model_state_dict"], strict=True)
    assert restored.padding_semantics == MASKED_PADDING
    assert restored.pad_token_id == 7
    model.eval()
    restored.eval()
    ids, mask = inputs()
    with torch.inference_mode():
        original = forward(model, key, ids, mask, None, 0.4)
        reloaded = forward(restored, key, ids, mask, None, 0.4)
    for name in ["aspect_logits", "sentiment_logits"]:
        torch.testing.assert_close(original[name], reloaded[name], atol=0, rtol=0)


@pytest.mark.parametrize("key", NEURAL_MODELS)
def test_missing_checkpoint_version_and_original_serving_weights_retain_legacy_behavior(key):
    config = config_for(key)
    del config["padding_semantics"]
    model, _ = make_model(config)
    assert model.padding_semantics == LEGACY_PADDING
    embedding = model.embed if key == "LSTM + Attention" else model.word_embedder
    assert embedding.padding_idx is None
    serving, _, _, _ = _load_model(key)
    assert serving.padding_semantics == LEGACY_PADDING


@pytest.mark.parametrize("key", NEURAL_MODELS)
@pytest.mark.parametrize("invalid", ["empty", "left", "hole", "shape", "nonbinary"])
def test_invalid_masks_fail_explicitly_instead_of_including_padding_or_producing_nan(key, invalid):
    model, _ = make_model(config_for(key))
    ids, mask = inputs()
    if invalid == "empty":
        mask[0] = 0
    elif invalid == "left":
        mask[0, 0] = 0
    elif invalid == "hole":
        mask[0, 2] = 0
    elif invalid == "shape":
        mask = mask[:, :-1]
    else:
        mask[0, 0] = 2
    with pytest.raises(ValueError):
        forward(model, key, ids, mask, None, 0.4)


def test_external_embedding_initialization_zeros_only_the_recorded_padding_row(tmp_path):
    import numpy as np

    config = config_for("LSTM Raw")
    model, _ = make_model(config)
    matrix = np.ones((64, 16), dtype=np.float32)
    path = tmp_path / "aligned.npy"
    np.save(path, matrix)
    initialize_embeddings(model, config, path)
    assert torch.count_nonzero(model.word_embedder.weight[7]) == 0
    assert torch.equal(model.word_embedder.weight[9], torch.ones(16))


def test_masked_softmax_stays_finite_with_empty_rows_when_used_as_a_standalone_helper():
    scores = torch.randn(2, 4, requires_grad=True)
    mask = torch.tensor([[0, 0, 0, 0], [1, 1, 0, 0]], dtype=torch.bool)
    weights = masked_softmax(scores, mask)
    assert torch.isfinite(weights).all()
    assert weights[0].sum() == 0
    torch.testing.assert_close(weights[1].sum(), torch.tensor(1.0))
    weights.sum().backward()
    assert torch.isfinite(scores.grad).all()
