"""Measure current artifacts on an explicit CSV. Never overwrite reported paper scores."""

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from absa.core.evaluation import SENTIMENT_INDEX, scores, targets
from absa.core.inference import MAX_TOKENS, MODELS, _load_model, get_tokenizer
from absa.core.preprocessing import preprocess_attention, preprocess_neural_original
from absa.models.svm import ASPECTS, SENTIMENTS, artifact_dir, load_svm, predict_svm
from absa.paths import CHECKPOINT_DIR, resolve_path


def evaluate_model(frame, key, batch_size=32):
    all_categories, all_sentiments = [], []
    start = perf_counter()
    truncated = 0
    if key == "SVM":
        decisions, _ = predict_svm(frame.comment.tolist())
        cats = decisions[:, :10].astype(int)
        sents = np.full(cats.shape, -1)
        for raw, label in SENTIMENTS.items():
            sents[(decisions[:, 10:] == raw) & (cats == 1)] = SENTIMENT_INDEX[label]
        all_categories.append(cats)
        all_sentiments.append(sents)
    else:
        model, module, device, vocab = _load_model(key)
        tokenizer = get_tokenizer()
        if vocab not in (tokenizer.vocab_size, len(tokenizer)):
            raise ValueError("Tokenizer/checkpoint vocabulary mismatch")
        transform = (
            preprocess_attention if key == "LSTM + Attention" else preprocess_neural_original
        )
        texts = [transform(t) for t in frame.comment]
        for offset in range(0, len(texts), batch_size):
            block = texts[offset : offset + batch_size]
            truncated += sum(len(tokenizer(t)["input_ids"]) > MAX_TOKENS for t in block)
            encoded = tokenizer(
                block,
                padding="max_length",
                truncation=True,
                max_length=MAX_TOKENS,
                return_tensors="pt",
            )
            tokens = encoded["input_ids"].to(device)
            if int(tokens.max()) >= vocab or int(tokens.min()) < 0:
                raise ValueError("Unsupported token ID")
            with torch.inference_mode():
                kwargs = (
                    {}
                    if key == "LSTM + Attention"
                    else {"labels": None, "mask": encoded["attention_mask"].to(device)}
                )
                output = model(tokens, threshold=MODELS[key].threshold, **kwargs)
            cats = np.zeros((len(block), 10), dtype=int)
            sents = np.full(cats.shape, -1)
            for j, aspect in enumerate(ASPECTS):
                k = module.aspect2idx[aspect]
                cats[:, j] = output["pred_category"][:, k].cpu().numpy()
                raw = output["pred_sentiment"][:, k].cpu().numpy()
                for label, index in module.sentiment2idx.items():
                    sents[(raw == index) & (cats[:, j] == 1), j] = SENTIMENT_INDEX[label]
            all_categories.append(cats)
            all_sentiments.append(sents)
    gold_cats, gold_sents = targets(frame.label)
    return dict(
        model=key,
        samples=len(frame),
        elapsed_seconds=round(perf_counter() - start, 3),
        truncated_reviews=truncated,
        **scores(
            gold_cats, gold_sents, np.concatenate(all_categories), np.concatenate(all_sentiments)
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=Path("data/datasets/UIT-ViSFD/Test.csv"))
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--limit", type=int, help="Explicit diagnostic subset, never labelled a full test score"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/evaluations/checkpoint_evaluation.json")
    )
    args = parser.parse_args()
    args.test = resolve_path(args.test)
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("batch-size and limit must be positive")
    torch.set_num_threads(int(os.environ.get("ABSA_TORCH_THREADS", "1")))
    frame = pd.read_csv(args.test, dtype=str, keep_default_na=False)
    if not {"comment", "label"}.issubset(frame.columns) or frame.empty:
        parser.error("test CSV needs nonempty comment and label columns")
    if args.limit:
        frame = frame.head(args.limit)
    payload = dict(
        schema_version=1,
        measured_at=datetime.now(timezone.utc).isoformat(),
        dataset=str(args.test),
        dataset_sha256=hashlib.sha256(args.test.read_bytes()).hexdigest(),
        subset_limit=args.limit,
        models=[],
        errors=[],
    )
    for key in args.models:
        try:
            row = evaluate_model(frame, key, args.batch_size)
            if key == "SVM":
                _, _, metadata = load_svm(str(artifact_dir()))
                row["evaluation_status"] = (
                    "Chẩn đoán; SVM gốc có rò rỉ Train/Test"
                    if metadata["origin"] == "original_project_artifacts"
                    else "SVM huấn luyện mới; xem metadata và checksum tập dữ liệu"
                )
                row["artifact_hashes"] = metadata["hashes"]
                row["probability_method"] = metadata.get("probability_method")
                row["classifier"] = metadata["classifier"]
            else:
                row["evaluation_status"] = "Đo checkpoint; chưa xác minh tập huấn luyện gốc"
                path = (
                    Path(os.environ.get("ABSA_MODEL_DIR", CHECKPOINT_DIR)) / MODELS[key].checkpoint
                )
                row["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            payload["models"].append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        except Exception as exc:
            payload["errors"].append(dict(model=key, error=str(exc)))
            print(f"FAILED {key}: {exc}", flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    if payload["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
