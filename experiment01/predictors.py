"""Predictor contract for current models and future Transformer adapters.

predict(texts, batch_size) returns canonical aspect_scores [N,10] and unmasked
sentiment predictions [N,10], plus sentiment_scores [N,10,3] or None. Metadata
must state score kind and provenance. Future PhoBERT/BamiBERT/CafeBERT adapters
can implement this interface without changing metric/split/threshold code.
"""

from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from absa.core.evaluation import SENTIMENT_INDEX
from absa.models.svm import ASPECTS, SENTIMENTS, load_svm
from training.data import sha256, transform_for
from training.models import forward, make_model


class NeuralPredictor:
    def __init__(self, path):
        self.path = Path(path)
        checkpoint = torch.load(self.path / "best.pt", map_location="cpu", weights_only=True)
        self.config = checkpoint["config"]
        self.name = self.config["model"]
        self.model, self.module = make_model(self.config)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.cpu().eval()
        for name, digest in self.config["tokenizer_hashes"].items():
            if sha256(self.path / "tokenizer" / name) != digest:
                raise ValueError("Tokenizer changed since training")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.path / "tokenizer", use_fast=False, local_files_only=True, trust_remote_code=False
        )
        self.default_threshold = self.config["threshold"]
        self.metadata = dict(
            model=self.name,
            run=str(self.path),
            checkpoint=str(self.path / "best.pt"),
            checkpoint_sha256=sha256(self.path / "best.pt"),
            epoch=checkpoint["epoch"],
            original_selection_metric=checkpoint["selection_metric"],
            aspect_score_kind="uncalibrated_sigmoid",
            sentiment_score_kind="uncalibrated_softmax",
            config=self.config,
        )

    def inputs(self, texts):
        return self.tokenizer(
            [transform_for(self.name)(t) for t in texts],
            padding="max_length",
            truncation=True,
            max_length=self.config["max_tokens"],
            return_tensors="pt",
        )

    def predict(self, texts, batch_size):
        cats, sents = [], []
        order = [self.module.aspect2idx[a] for a in ASPECTS]
        sent_order = [self.module.sentiment2idx[label] for label in SENTIMENT_INDEX]
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                encoded = self.inputs(texts[start : start + batch_size])
                output = forward(
                    self.model,
                    self.name,
                    encoded["input_ids"],
                    encoded["attention_mask"],
                    None,
                    self.default_threshold,
                )
                cats.append(output["aspect_scores"][:, order].cpu().numpy())
                sents.append(output["sentiment_scores"][:, order][:, :, sent_order].cpu().numpy())
        probabilities = np.concatenate(sents)
        return dict(
            aspect_scores=np.concatenate(cats),
            raw_sentiments=probabilities.argmax(-1),
            sentiment_scores=probabilities,
        )


class SVMPredictor:
    def __init__(self, path):
        self.path = Path(path)
        self.model, self.vectorizer, meta = load_svm(str(self.path.resolve()))
        self.model.n_jobs = 1  # identical one-thread inference conditions
        self.name = "SVM"
        self.default_threshold = 0.0
        self.config = meta
        self.metadata = dict(
            model=self.name,
            run=str(self.path),
            artifact_hashes=meta["hashes"],
            aspect_score_kind="signed_svc_decision_margin",
            sentiment_score_kind=None,
            config=meta,
        )

    def predict(self, texts, batch_size):
        aspects, sentiments = [], []
        for start in range(0, len(texts), batch_size):
            features = self.vectorizer.transform(
                [transform_for("SVM")(t) for t in texts[start : start + batch_size]]
            )
            aspects.append(
                np.column_stack(
                    [e.decision_function(features) for e in self.model.estimators_[:10]]
                )
            )
            raw = np.column_stack([e.predict(features) for e in self.model.estimators_[10:]])
            canonical = np.full(raw.shape, -1, dtype=int)
            for index, label in SENTIMENTS.items():
                canonical[raw == index] = SENTIMENT_INDEX[label]
            sentiments.append(canonical)
        return dict(
            aspect_scores=np.concatenate(aspects),
            raw_sentiments=np.concatenate(sentiments),
            sentiment_scores=None,
        )
