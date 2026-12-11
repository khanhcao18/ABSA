"""Exact existing data helpers; unused recurrent preprocessing dependencies omitted."""

import hashlib
import re
import unicodedata
from pathlib import Path

import pandas as pd

from absa.core.evaluation import targets


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def review_key(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).casefold()).strip()


def read_split(path):
    path = Path(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if frame.empty or not {"comment", "label"}.issubset(frame.columns):
        raise ValueError(f"{path}: expected a nonempty CSV with comment and label columns.")
    if any(not any(c.isalpha() for c in text) for text in frame.comment):
        raise ValueError(
            f"{path}: blank/non-text review; fix the source rather than silently dropping it."
        )
    targets(frame.label)  # Validate labels, including contradictory annotations.
    return frame
