"""Fresh, auditable model creation and explicit device/reproducibility controls."""

import os
import random
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

from absa.core.inference import NEURAL_MODELS
from training.data import sha256


def seed_everything(seed, deterministic=True):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic


def choose_device(request):
    choices = {
        "cpu": True,
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
    }
    if request == "auto":
        request = next(d for d in ("cuda", "mps", "cpu") if choices[d])
    if request not in choices or not choices[request]:
        raise ValueError(f"Requested device {request} unavailable; detected {choices}.")
    return torch.device(request)


def make_model(config):
    key = config["model"]
    spec = NEURAL_MODELS[key]
    module = import_module(spec.module)
    dim = config["embedding_dim"]
    if dim < 2 or (key != "LSTM + Attention" and dim % 2):
        raise ValueError("Embedding dimension must be positive and even for bidirectional models.")
    weights = torch.empty(config["vocab_size"], dim)
    torch.nn.init.normal_(weights, mean=0, std=0.1)
    if key == "LSTM + Attention":
        model = module.ATAE_LSTM(weights, hidden_dim=config["hidden_dim"], embedding_dim=dim)
        embedding = model.embed
    else:
        embedding = torch.nn.Embedding(config["vocab_size"], dim)
        with torch.no_grad():
            embedding.weight.copy_(weights)
        model = getattr(module, spec.network)(embedding, module.aspect2idx, module.sentiment2idx)
    embedding.weight.requires_grad_(not config.get("freeze_embeddings", False))
    if config.get("dropout") is not None:
        for layer in model.modules():
            if isinstance(layer, torch.nn.Dropout):
                layer.p = config["dropout"]
    return model, module


def initialize_embeddings(model, config, matrix_path=None):
    if matrix_path:
        matrix = np.load(matrix_path, allow_pickle=False)
        embedding = model.embed if config["model"] == "LSTM + Attention" else model.word_embedder
        if tuple(matrix.shape) != tuple(embedding.weight.shape) or not np.isfinite(matrix).all():
            raise ValueError(
                "Embedding matrix must be finite and exactly match tokenizer-ID rows / embedding dimensions."
            )
        with torch.no_grad():
            embedding.weight.copy_(torch.as_tensor(matrix, dtype=torch.float32))
        return dict(
            kind="external_matrix",
            path=str(Path(matrix_path).resolve()),
            sha256=sha256(matrix_path),
            caveat="Shape verified; token-ID alignment and external training-data provenance must be supplied by the experiment author.",
        )
    return dict(
        kind="seeded_random",
        caveat="Random-embedding baseline; not a reproduction of the report's FastText initialization. No existing trained checkpoint was used.",
    )


def forward(model, key, ids, mask, labels, threshold):
    if key == "LSTM + Attention":
        return model(ids, labels=labels, threshold=threshold)
    return model(ids, labels=labels, mask=mask, threshold=threshold)
