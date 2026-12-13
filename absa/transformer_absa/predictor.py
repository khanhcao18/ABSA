"""Experiment 1A-compatible outputs from a saved Transformer run."""

from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from training.data import sha256
from training.models import choose_device
from transformer_absa.common import ROOT
from transformer_absa.data import tokenize
from transformer_absa.model import TransformerABSA
from transformer_absa.preprocessing import TextProcessor


class TransformerPredictor:
    def __init__(self, run, device="cpu", checkpoint="best.pt", vncorenlp_dir=None):
        self.path = Path(run)
        saved = torch.load(self.path / checkpoint, map_location="cpu", weights_only=True)
        self.config = saved["config"]
        self.name = self.config["model_name"]
        self.device = choose_device(device)
        self.model = TransformerABSA.from_saved_config(
            self.path / "encoder", self.config["dropout"]
        )
        self.model.load_state_dict(saved["model_state_dict"], strict=True)
        self.model.to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.path / "tokenizer", local_files_only=True, trust_remote_code=False
        )
        for name, digest in self.config["tokenizer_hashes"].items():
            if sha256(self.path / "tokenizer" / name) != digest:
                raise ValueError("Saved tokenizer changed")
        self.processor = TextProcessor(
            self.config["preprocessing"]["kind"],
            ROOT / "cache/preprocessed.sqlite",
            vncorenlp_dir or self.config.get("vncorenlp_dir"),
        )
        if self.processor.signature != self.config["preprocessing_signature"]:
            raise ValueError("Preprocessing assets changed since training")
        self.threshold = saved["threshold"]
        self.epoch = saved["epoch"]
        self.checkpoint_hash = sha256(self.path / checkpoint)
        self.default_threshold = self.threshold
        self.metadata = dict(
            model=self.name,
            run=str(self.path),
            checkpoint_sha256=self.checkpoint_hash,
            epoch=self.epoch,
            aspect_score_kind="uncalibrated_sigmoid",
            sentiment_score_kind="uncalibrated_softmax",
            config=self.config,
        )

    def inputs(self, texts, use_cache=True):
        return tokenize(
            self.processor.process(texts, use_cache=use_cache),
            self.tokenizer,
            self.config["max_length"],
        )

    def predict(self, texts, batch_size, use_cache=True):
        acd = []
        sc = []
        aspect_logits = []
        sentiment_logits = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                encoded = self.inputs(texts[start : start + batch_size], use_cache)
                out = self.model(
                    encoded["input_ids"].to(self.device), encoded["attention_mask"].to(self.device)
                )
                acd.append(out["aspect_logits"].sigmoid().cpu().numpy())
                sc.append(out["sentiment_logits"].softmax(-1).cpu().numpy())
                aspect_logits.append(out["aspect_logits"].float().cpu().numpy())
                sentiment_logits.append(out["sentiment_logits"].float().cpu().numpy())
        probabilities = np.concatenate(sc)
        return dict(
            aspect_scores=np.concatenate(acd),
            raw_sentiments=probabilities.argmax(-1),
            sentiment_scores=probabilities,
            aspect_logits=np.concatenate(aspect_logits),
            sentiment_logits=np.concatenate(sentiment_logits),
        )
