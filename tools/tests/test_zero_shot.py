"""Training-free decoding, padding invariance and unchanged encoder weights."""

import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from transformer_absa import zero_shot as zs


class Processor:
    spec = {"kind": "raw_nfc"}

    def __init__(self, *args):
        pass

    def process(self, texts):
        return texts


class Tokenizer:
    def __call__(self, texts, **kwargs):
        rows = [[1, *[3 + sum(map(ord, word)) % 29 for word in text.split()], 2] for text in texts]
        rows = [row[: kwargs["max_length"]] for row in rows]
        width = max(map(len, rows))
        ids = torch.tensor([row + [0] * (width - len(row)) for row in rows])
        return {"input_ids": ids, "attention_mask": (ids != 0).long()}


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(32, 8)
        self.dropout = nn.Dropout(0.7)
        self.config = SimpleNamespace(max_position_embeddings=132)

    def forward(self, input_ids, attention_mask, return_dict):
        return SimpleNamespace(last_hidden_state=self.dropout(self.embedding(input_ids)))


def test_absent_neutral_and_sentiment_decisions_are_distinct():
    labels = np.eye(40, dtype=np.float32)
    selected = [0, 1, 2, 3, 0, 0, 0, 0, 0, 0]
    review = sum(labels[4 * i + status] for i, status in enumerate(selected))[None, :]
    detected, sentiments, similarity = zs.decode(review, labels)
    assert detected.tolist() == [[0, 1, 1, 1, 0, 0, 0, 0, 0, 0]]
    assert sentiments[0, 1:4].tolist() == [0, 1, 2]
    assert similarity.shape == (1, 10, 4)
    assert len(zs.descriptions()) == 40
    assert all(name in zs.ASPECT_TEXT for name in zs.ASPECTS)


def test_embeddings_ignore_padding_and_never_update_encoder():
    torch.manual_seed(42)
    model = Encoder()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    single = zs.embeddings(model, Tokenizer(), Processor(), ["pin đẹp"], "cpu", 2, 128)
    batch = zs.embeddings(
        model,
        Tokenizer(),
        Processor(),
        ["pin đẹp", "camera chụp ảnh màn hình sắc nét"],
        "cpu",
        2,
        128,
    )
    np.testing.assert_allclose(single[0], batch[0], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(batch, axis=1), 1, atol=1e-6)
    assert not model.training
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


@pytest.mark.parametrize("missing", [False, True])
def test_evaluation_exports_protocol_and_rejects_random_encoder_parameters(
    tmp_path, monkeypatch, missing
):
    data = tmp_path / "test.csv"
    pd.DataFrame(
        {
            "comment": ["pin đẹp", "camera kém"],
            "label": ["{BATTERY#Positive};", "{CAMERA#Negative};"],
        }
    ).to_csv(data, index=False)
    model = Encoder()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    monkeypatch.setattr(zs.AutoTokenizer, "from_pretrained", lambda *a, **k: Tokenizer())
    monkeypatch.setattr(
        zs.AutoModel,
        "from_pretrained",
        lambda *a, **k: (model, {"missing_keys": ["embedding.weight"] if missing else []}),
    )
    monkeypatch.setattr(zs, "TextProcessor", Processor)
    args = argparse.Namespace(
        output=tmp_path / "out",
        data=data,
        limit=None,
        model_name="bamibert",
        device="cpu",
        threads=1,
        hf_cache=str(tmp_path / "cache"),
        max_length=128,
        text_cache=str(tmp_path / "text"),
        vncorenlp_dir=None,
        batch_size=2,
    )
    if missing:
        with pytest.raises(ValueError, match="missing encoder parameters"):
            zs.evaluate(args)
        assert not (args.output / "metrics.json").exists()
        return
    result = zs.evaluate(args)
    protocol = json.loads((args.output / "protocol.json").read_text())
    assert protocol["trainable_parameters"] == 0
    assert not protocol["classifier_trained"] and not protocol["encoder_fine_tuned"]
    assert not protocol["thresholds_tuned"]
    assert result["samples"] == 2 and result["method"] == "zero_shot_cosine_v1"
    predictions = np.load(args.output / "predictions.npz")
    assert predictions["cosine_similarities"].shape == (2, 10, 4)
    assert predictions["gold_aspects"].sum() == 2
    assert not list(args.output.glob("*.pt"))
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
