"""One frozen, common Test subset, never model-specific evaluation populations."""

import hashlib
from collections import defaultdict

from training.data import review_key, transform_for

TEXT_TRANSFORMS = ["SVM", "LSTM Raw", "LSTM + Attention"]


def text_overlap(train, dev, test):
    reasons = defaultdict(list)
    audit = {}
    transforms = [("normalized", review_key)] + [
        (name, transform_for(name)) for name in TEXT_TRANSFORMS
    ]
    for name, transform in transforms:
        reference = {review_key(transform(t)) for t in list(train.comment) + list(dev.comment)}
        positions = [i for i, t in enumerate(test.comment) if review_key(transform(t)) in reference]
        audit[name] = positions
        for i in positions:
            reasons[i].append("train_or_dev_text:" + name)
    return reasons, audit


def token_keys(predictor, texts, batch_size):
    keys = []
    for start in range(0, len(texts), batch_size):
        ids = predictor.inputs(texts[start : start + batch_size])["input_ids"].numpy()
        keys.extend(hashlib.sha256(row.tobytes()).hexdigest() for row in ids)
    return keys


def freeze_ids(test, reasons):
    records = []
    for i, row in test.reset_index(drop=True).iterrows():
        records.append(
            dict(
                sample_id=f"UIT-ViSFD:Test:{i:06d}",
                source_row_position=i,
                review_sha256=hashlib.sha256(row.comment.encode()).hexdigest(),
                retained=i not in reasons,
                reasons=reasons.get(i, []),
            )
        )
    return records
