"""Immutable split inputs, group-aware derivation and model-specific tensor encoding."""

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from absa.core.evaluation import SENTIMENT_INDEX, targets
from absa.core.preprocessing import preprocess_attention, preprocess_neural_original, preprocess_svm
from absa.models.svm import ASPECTS
from absa.paths import resolve_path


def sha256(path):
    return hashlib.sha256(resolve_path(path).read_bytes()).hexdigest()


def review_key(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).casefold()).strip()


def read_split(path):
    path = resolve_path(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if frame.empty or not {"comment", "label"}.issubset(frame.columns):
        raise ValueError(f"{path}: expected a nonempty CSV with comment and label columns.")
    if any(not any(c.isalpha() for c in text) for text in frame.comment):
        raise ValueError(
            f"{path}: blank/non-text review; fix the source rather than silently dropping it."
        )
    targets(frame.label)  # Validate labels, including contradictory annotations.
    return frame


def transform_for(model):
    if model == "SVM":
        return preprocess_svm
    return preprocess_attention if model == "LSTM + Attention" else preprocess_neural_original


def ensure_disjoint(left, right, transform=None):
    left_keys = {review_key(t) for t in left.comment}
    right_keys = {review_key(t) for t in right.comment}
    overlap = left_keys & right_keys
    if transform:
        overlap |= {review_key(transform(t)) for t in left.comment} & {
            review_key(transform(t)) for t in right.comment
        }
    if overlap:
        raise ValueError(
            f"Data leakage: {len(overlap)} overlapping review(s) across splits. Use disjoint splits; source files were not changed."
        )


def derive_splits(source, output, fraction=0.125, seed=42, smoke=False):
    """Only read Train; never invent an original Dev or touch original split files."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Split output must be a new/empty directory.")
    if not 0 < fraction < 1:
        raise ValueError("Development fraction must be between 0 and 1.")
    frame = read_split(source)
    # Group equivalent text under every serving transform, including aggressive SVM cleaning.
    # Union-find prevents a differently punctuated copy from crossing Train/Dev.
    parent = list(range(len(frame)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for transform in (review_key, preprocess_svm, preprocess_neural_original, preprocess_attention):
        seen = {}
        for i, text in enumerate(frame.comment):
            key = review_key(transform(text))
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    groups = {}
    for i in range(len(frame)):
        groups.setdefault(find(i), []).append(i)
    group_list = list(groups.values())
    rng = np.random.default_rng(seed)
    rng.shuffle(group_list)
    target_dev = max(1, round(len(frame) * fraction))
    dev_idx, train_idx = [], []
    for group in group_list:
        (dev_idx if len(dev_idx) < target_dev else train_idx).extend(group)
    if smoke:
        # Bounded real data fixture, still grouped and clearly labelled a smoke run.
        train_idx = train_idx[:400]
        dev_idx = dev_idx[:16]
    if not train_idx or not dev_idx:
        raise ValueError("Not enough independent text groups for disjoint Train/Dev.")
    output.mkdir(parents=True, exist_ok=True)
    for name, indices in (("train", train_idx), ("dev", dev_idx)):
        frame.iloc[indices].to_csv(output / f"{name}.csv", index=False)
    manifest = dict(
        kind="derived_train_only_smoke" if smoke else "derived_train_only_holdout",
        source=str(resolve_path(source)),
        source_sha256=sha256(source),
        seed=seed,
        original_dev_available=False,
        dev_fraction=fraction,
        grouping="union of NFC/casefold/whitespace and all three model transforms",
        source_row_positions={"train": train_idx, "dev": dev_idx},
        rows={"train": len(train_idx), "dev": len(dev_idx)},
        hashes={name: sha256(output / f"{name}.csv") for name in ("train", "dev")},
        note="Derived from Train only; not the missing original 1112-review Dev split. Test was not read.",
    )
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def encode_frame(frame, module, tokenizer, model, max_tokens=128):
    transform = transform_for(model)
    texts = [transform(text) for text in frame.comment]
    if any(not any(c.isalpha() for c in text) for text in texts):
        raise ValueError("A review is empty after the selected model's preprocessing.")
    encoded = tokenizer(
        texts, padding="max_length", truncation=True, max_length=max_tokens, return_tensors="pt"
    )
    cats, sents = targets(frame.label)
    labels = np.full((len(frame), 20), -1, dtype=np.float32)
    for aspect, k in module.aspect2idx.items():
        j = ASPECTS.index(aspect)
        labels[:, k] = cats[:, j]
        for label, canonical in SENTIMENT_INDEX.items():
            labels[sents[:, j] == canonical, k + 10] = module.sentiment2idx[label]
    return TensorDataset(encoded["input_ids"], encoded["attention_mask"], torch.from_numpy(labels))
