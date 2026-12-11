"""Documented, model-specific preprocessing with a content-addressed SQLite cache."""

import hashlib
import json
import os
import sqlite3
import unicodedata
from pathlib import Path

import regex

from training.data import sha256

_SEGMENTERS = {}


class TextProcessor:
    def __init__(self, kind, cache_path, vncorenlp_dir=None):
        if kind not in ("raw_nfc", "vncorenlp_wseg"):
            raise ValueError("Unsupported preprocessing")
        self.kind = kind
        self.segmenter = None
        self.vncorenlp_dir = Path(vncorenlp_dir).resolve() if vncorenlp_dir else None
        self.spec = dict(
            kind=kind,
            unicode="NFC",
            case="preserved",
            punctuation="preserved",
            negation="preserved",
            emoji="preserved",
            version=1,
        )
        if kind == "vncorenlp_wseg":
            if self.vncorenlp_dir is None:
                raise ValueError("PhoBERT requires --vncorenlp-dir; no whitespace fallback exists.")
            files = [
                self.vncorenlp_dir / "VnCoreNLP-1.2.jar",
                self.vncorenlp_dir / "models/wordsegmenter/vi-vocab",
                self.vncorenlp_dir / "models/wordsegmenter/wordsegmenter.rdr",
            ]
            if not all(p.is_file() for p in files):
                raise ValueError(
                    "Missing VnCoreNLP wseg assets; run setup_transformers.py --segmenter first."
                )
            self.spec.update(
                version=2,
                emoji="protected_grapheme_round_trip_for_pyjnius_unicode",
                tool="py_vncorenlp",
                annotators=["wseg"],
                tone_normalization="VnCoreNLP official pipeline",
                asset_hashes={str(p.relative_to(self.vncorenlp_dir)): sha256(p) for p in files},
            )
        self.signature = hashlib.sha256(json.dumps(self.spec, sort_keys=True).encode()).hexdigest()
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = sqlite3.connect(cache_path)
        self.cache.execute(
            "CREATE TABLE IF NOT EXISTS texts (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )

    def _uncached(self, text):
        text = unicodedata.normalize("NFC", text).strip()
        if self.kind == "raw_nfc":
            return text
        if self.segmenter is None and self.signature in _SEGMENTERS:
            self.segmenter = _SEGMENTERS[self.signature]
        if self.segmenter is None:
            import py_vncorenlp

            original_directory = os.getcwd()
            try:
                self.segmenter = py_vncorenlp.VnCoreNLP(
                    annotators=["wseg"], save_dir=str(self.vncorenlp_dir), max_heap_size="-Xmx512m"
                )
            finally:
                os.chdir(original_directory)
            _SEGMENTERS[self.signature] = self.segmenter
        # PyJNIus/Java wrapper can truncate supplementary-plane emoji to BMP.
        # Protect complete emoji graphemes and restore them after official wseg.
        protected = {}
        pieces = []
        for cluster in regex.findall(r"\X", text):
            if any(ord(c) > 0xFFFF for c in cluster) or regex.search(
                r"\p{Extended_Pictographic}|\p{Regional_Indicator}", cluster
            ):
                code = "X" * (len(protected) + 1)
                marker = "ABSAEMOJIMARKER" + code + "END"
                while marker in text:
                    marker += "X"
                protected[marker] = cluster
                pieces.append(marker)
            else:
                pieces.append(cluster)
        segmented = " ".join(self.segmenter.word_segment("".join(pieces)))
        for marker, cluster in protected.items():
            if marker not in segmented:
                raise ValueError(
                    "Segmenter altered an emoji placeholder; refusing information loss"
                )
            segmented = segmented.replace(marker, cluster)
        return segmented

    def process(self, texts, use_cache=True):
        values = []
        for text in texts:
            key = hashlib.sha256((self.signature + "\0" + text).encode()).hexdigest()
            found = (
                self.cache.execute("SELECT value FROM texts WHERE key=?", (key,)).fetchone()
                if use_cache
                else None
            )
            value = found[0] if found else self._uncached(text)
            if not value:
                raise ValueError(
                    "Preprocessing produced empty text; source was not silently dropped."
                )
            if use_cache and found is None:
                self.cache.execute("INSERT OR REPLACE INTO texts VALUES (?,?)", (key, value))
            values.append(value)
        self.cache.commit()
        return values
