"""Canonical target tensors and preprocessing/input-equivalence leakage guards."""

import hashlib

import numpy as np
import torch
from torch.utils.data import TensorDataset, default_collate

from absa.core.evaluation import targets
from training.data import review_key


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
