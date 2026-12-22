"""Canonical target tensors and preprocessing/input-equivalence leakage guards."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset, default_collate

from absa.core.evaluation import targets
from training.data import ensure_disjoint, read_split, review_key, sha256


def validate_data_manifest(train, dev, manifest_path):
    """Verify explicit, versioned Train/Dev inputs without reading Test."""
    manifest = json.loads(Path(manifest_path).read_text())
    identities = {}
    frames = {}
    for name, path in (("train", train), ("dev", dev)):
        digest = sha256(path)
        if digest != manifest["files"][f"{name}.csv"]:
            raise ValueError(f"{name} does not match the supplied data manifest")
        frames[name] = read_split(path)
        if len(frames[name]) != manifest["rows"][name]:
            raise ValueError(f"{name} row count does not match the supplied data manifest")
        identities[name] = dict(sha256=digest, rows=len(frames[name]))
    ensure_disjoint(frames["train"], frames["dev"])
    return dict(
        dataset_id=manifest["dataset_id"],
        data_manifest_sha256=sha256(manifest_path),
        split_hashes=identities,
    )


def dynamic_collate(batch):
    """Trim only right-padding; non-padding token IDs and labels are unchanged."""
    ids, mask, aspects, sentiments = default_collate(batch)
    width = max(1, int(mask.sum(dim=1).max()))
    return ids[:, :width].contiguous(), mask[:, :width].contiguous(), aspects, sentiments


def tokenize(texts, tokenizer, max_length):
    return tokenizer(
        texts, padding="max_length", truncation=True, max_length=max_length, return_tensors="pt"
    )


def input_keys(encoded):
    return [
        hashlib.sha256(row.numpy().astype(np.int64).tobytes()).hexdigest()
        for row in encoded["input_ids"]
    ]


def overlap_positions(reference_texts, other_texts, reference_ids, other_ids):
    texts = {review_key(t) for t in reference_texts}
    ids = set(reference_ids)
    return [
        i
        for i, (text, key) in enumerate(zip(other_texts, other_ids, strict=True))
        if review_key(text) in texts or key in ids
    ]


def encode(frame, tokenizer, processor, max_length):
    texts = processor.process(list(frame.comment))
    tokens = tokenize(texts, tokenizer, max_length)
    cats, sents = targets(frame.label)
    dataset = TensorDataset(
        tokens["input_ids"],
        tokens["attention_mask"],
        torch.tensor(cats, dtype=torch.float32),
        torch.tensor(sents, dtype=torch.long),
    )
    return dataset, texts, input_keys(tokens)
