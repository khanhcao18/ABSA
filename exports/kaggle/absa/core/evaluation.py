"""Explicit label parsing and separately named ABSA evaluation conventions."""

import re

import numpy as np
from sklearn.metrics import f1_score

from absa.models.svm import ASPECTS

# Canonical evaluation mapping, independent of every checkpoint's output indices.
SENTIMENT_INDEX = {"Positive": 0, "Negative": 1, "Neutral": 2}


def parse_label(label):
    if not isinstance(label, str):
        raise ValueError("Nhãn dữ liệu phải là chuỗi {ASPECT#Sentiment};.")
    categories = np.zeros(10, dtype=int)
    sentiments = np.full(10, -1, dtype=int)
    entries = re.findall(r"\{([^{}]+)\}", label)
    remaining = re.sub(r"\{[^{}]+\}|[;\s]", "", label)
    if remaining:
        raise ValueError(f"Định dạng nhãn không hợp lệ: {label}")
    for entry in entries:
        if entry == "OTHERS":
            continue
        if "#" not in entry:
            raise ValueError(f"Nhãn không hợp lệ: {entry}")
        aspect, polarity = entry.split("#", 1)
        if aspect not in ASPECTS or polarity not in SENTIMENT_INDEX:
            raise ValueError(f"Nhãn không được hỗ trợ: {entry}")
        index = ASPECTS.index(aspect)
        value = SENTIMENT_INDEX[polarity]
        if categories[index] and sentiments[index] != value:
            raise ValueError(f"Một khía cạnh có nhiều cảm xúc mâu thuẫn: {aspect}")
        categories[index], sentiments[index] = 1, value
    return categories, sentiments


def targets(labels):
    parsed = [parse_label(label) for label in labels]
    return np.stack([p[0] for p in parsed]), np.stack([p[1] for p in parsed])


def scores(true_categories, true_sentiments, pred_categories, pred_sentiments):
    gold_present = true_categories.astype(bool)

    def f1(gold, pred, labels):
        return round(
            float(f1_score(gold, pred, labels=labels, average="macro", zero_division=0) * 100), 4
        )

    return {
        # This is the flattened metric in the supplied source, not per-aspect macro F1.
        "acd_flat_macro_f1": f1(true_categories.ravel(), pred_categories.ravel(), [0, 1]),
        "acd_per_aspect_positive_macro_f1": round(
            float(
                np.mean(
                    [
                        f1_score(true_categories[:, i], pred_categories[:, i], zero_division=0)
                        * 100
                        for i in range(10)
                    ]
                )
            ),
            4,
        ),
        "sc_flat_macro_with_absence_f1": f1(
            true_sentiments.ravel(), pred_sentiments.ravel(), [-1, 0, 1, 2]
        ),
        "sc_gold_aspects_macro_f1": f1(
            true_sentiments[gold_present], pred_sentiments[gold_present], [0, 1, 2]
        ),
        "sc_end_to_end_three_polarities_macro_f1": f1(
            true_sentiments.ravel(), pred_sentiments.ravel(), [0, 1, 2]
        ),
    }
