"""Prepare immutable shared baseline inputs; keep source labels as supplied."""

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from absa.core.preprocessing import (  # noqa: E402
    preprocess_attention,
    preprocess_neural_original,
    preprocess_svm,
)
from training.data import ensure_disjoint, read_split, review_key  # noqa: E402

TOKENIZER_DIR = ROOT / "data/tokenizers/bkai-vietnamese-bi-encoder"
TOKENIZER_FILES = ("added_tokens.json", "bpe.codes", "tokenizer_config.json", "vocab.txt")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_path(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def csv_bytes(frame):
    text = io.StringIO(newline="")
    frame.to_csv(text, index=False, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
    return text.getvalue().encode("utf-8")


def write_unchanged_or_new(path, payload):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Existing prepared input differs; choose a new version: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)


def prepare(old_train, synthetic, dev, output, test_reference=None):
    old_train, synthetic, dev, output = map(Path, (old_train, synthetic, dev, output))
    original, additional, heldout = map(read_split, (old_train, synthetic, dev))
    import pandas as pd

    frames = []
    for source, frame in (("UIT-ViSFD:Train", original), ("Synthetic_10k", additional)):
        part = frame.copy()
        if {"source", "source_index"} & set(part.columns):
            raise ValueError("Input already contains provenance columns; do not merge twice.")
        part["source_index"] = part["index"] if "index" in part else list(map(str, part.index))
        part["source"] = source
        frames.append(part)
    merged = pd.concat(frames, ignore_index=True).fillna("")
    merged["index"] = [str(i) for i in range(len(merged))]
    methods = {
        "normalized": review_key,
        "neural": preprocess_neural_original,
        "attention": preprocess_attention,
        "svm": preprocess_svm,
    }
    checks = {}
    references = {"dev": heldout}
    if test_reference is not None:
        references["clean_test_reference"] = read_split(test_reference)
    for name, reference in references.items():
        checks[name] = {}
        for method, transform in methods.items():
            ensure_disjoint(merged, reference, transform)
            checks[name][method] = "disjoint"

    train_payload, dev_payload = csv_bytes(merged), dev.read_bytes()
    label_counts = Counter()
    for label in merged.label:
        label_counts.update(re.findall(r"\{([^{}]+#[^{}]+)\}", label))
    manifest = {
        "dataset_id": output.name.replace("_", "-"),
        "rows": {
            "old_train": len(original),
            "synthetic": len(additional),
            "train": len(merged),
            "dev": len(heldout),
        },
        "inputs": {
            name: {"path": source_path(path), "sha256": digest(path)}
            for name, path in (("old_train", old_train), ("synthetic", synthetic), ("dev", dev))
        },
        "files": {
            "train.csv": hashlib.sha256(train_payload).hexdigest(),
            "dev.csv": hashlib.sha256(dev_payload).hexdigest(),
        },
        "annotation_policy": "Labels/comments preserved as supplied; no automatic semantic relabeling or row deletion.",
        "provenance": "Merged index is unique and sequential; source/source_index identify the input review.",
        "label_counts": dict(sorted(label_counts.items())),
        "overlap_checks": checks,
        "semantic_review": "Synthetic annotation questions remain documented in experiments/data_audits/synthetic_10k/manual_flags.csv; inclusion does not assert human-verified labels.",
        "dev_policy": "Byte-identical copy of the existing Dev holdout; no source Test or Dev rows are merged into Train.",
    }
    if test_reference is not None:
        manifest["test_reference"] = {
            "path": source_path(test_reference),
            "sha256": digest(test_reference),
            "rows": len(references["clean_test_reference"]),
        }
    payloads = {
        "train.csv": train_payload,
        "dev.csv": dev_payload,
        "manifest.json": (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode(),
    }
    # Preflight every destination so a different old manifest cannot leave half
    # of a replacement version written into the prepared directory.
    for name, payload in payloads.items():
        path = output / name
        if path.exists() and path.read_bytes() != payload:
            raise FileExistsError(f"Existing prepared input differs; choose a new version: {path}")
    for name, payload in payloads.items():
        write_unchanged_or_new(output / name, payload)
    return manifest


def bundle_tokenizer(source, output=TOKENIZER_DIR):
    from transformers import AutoTokenizer

    from absa.core.inference import TOKENIZER_ID, TOKENIZER_REVISION

    source, output = Path(source), Path(output)
    payloads = {name: (source / name).read_bytes() for name in TOKENIZER_FILES}
    tokenizer = AutoTokenizer.from_pretrained(
        source, use_fast=False, local_files_only=True, trust_remote_code=False
    )
    manifest = {
        "identifier": TOKENIZER_ID,
        "revision": TOKENIZER_REVISION,
        "vocab_size": tokenizer.vocab_size,
        "length": len(tokenizer),
        "pad_token_id": tokenizer.pad_token_id,
        "files": {name: hashlib.sha256(payload).hexdigest() for name, payload in payloads.items()},
    }
    payloads["manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
    for name, payload in payloads.items():
        path = output / name
        if path.exists() and path.read_bytes() != payload:
            raise FileExistsError(f"Existing tokenizer differs: {path}")
    for name, payload in payloads.items():
        write_unchanged_or_new(output / name, payload)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--old-train", type=Path, default=ROOT / "experiments/splits/derived_seed42/train.csv"
    )
    parser.add_argument(
        "--synthetic", type=Path, default=ROOT / "data/datasets/supplemental/Synthetic_10k.csv"
    )
    parser.add_argument(
        "--dev", type=Path, default=ROOT / "experiments/splits/derived_seed42/dev.csv"
    )
    parser.add_argument(
        "--test-reference", type=Path, default=ROOT / "experiments/exp01_main/clean_test.csv"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/splits/augmented_v1")
    parser.add_argument("--tokenizer-source", type=Path)
    args = parser.parse_args()
    tokenizer_source = args.tokenizer_source or (
        TOKENIZER_DIR if TOKENIZER_DIR.is_dir() else ROOT / ".cache/tokenizer"
    )
    tokenizer = bundle_tokenizer(tokenizer_source)
    dataset = prepare(args.old_train, args.synthetic, args.dev, args.output, args.test_reference)
    print(
        json.dumps(
            {"dataset": dataset["rows"], "output": str(args.output), "tokenizer": tokenizer},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
