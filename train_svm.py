"""Reconstruct the source BoW + 20 RBF SVC outputs, with train-only fitting."""

import argparse
import hashlib
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.multioutput import MultiOutputClassifier
from sklearn.svm import SVC

from evaluation import SENTIMENT_INDEX, scores, targets
from m_ml import ASPECTS, SENTIMENTS
from preprocessing import preprocess_svm


def read_split(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"comment", "label"}.issubset(frame.columns) or frame.empty:
        raise ValueError(f"{path}: cần cột comment, label và dữ liệu không rỗng.")
    if any(not any(c.isalpha() for c in preprocess_svm(text)) for text in frame.comment):
        raise ValueError(
            f"{path}: có nội dung rỗng sau tiền xử lý; sửa dữ liệu trước khi huấn luyện."
        )
    return frame


def svm_targets(labels):
    cats, sents = targets(labels)
    mapped = np.full(sents.shape, -1)
    for index, label in SENTIMENTS.items():
        mapped[sents == SENTIMENT_INDEX[label]] = index
    return np.concatenate([cats, mapped], axis=1)


def train(train_path, output_dir, test_path=None, dev_path=None):
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(
            "Thư mục đầu ra đã có dữ liệu. Chọn thư mục mới để giữ nguyên mô hình gốc."
        )
    training = read_split(train_path)
    y = svm_targets(training.label)
    if any(len(np.unique(y[:, i])) < 2 for i in range(20)):
        raise ValueError(
            "Tập train phải có ít nhất hai lớp cho từng classifier trong 20 đầu ra SVC."
        )
    vectorizer = CountVectorizer(max_features=10000)
    x = vectorizer.fit_transform([preprocess_svm(t) for t in training.comment])
    model = MultiOutputClassifier(SVC(C=10, gamma=0.01, kernel="rbf", probability=False))
    model.fit(x, y)
    metadata = dict(
        schema_version=1,
        origin="reconstructed_train_only",
        sklearn_version=sklearn.__version__,
        created_at=datetime.now(timezone.utc).isoformat(),
        aspects=list(ASPECTS),
        sentiments={str(k): v for k, v in SENTIMENTS.items()},
        absent_sentiment=-1,
        preprocessing="svm-training-v1",
        vectorizer="CountVectorizer(max_features=10000)",
        classifier="MultiOutputClassifier(SVC(C=10, gamma=0.01, kernel='rbf', probability=False))",
        decisions=[
            "Preserve source 20 independent SVC outputs including sentiment -1.",
            "Fit vocabulary and all classifiers on Train only; do not concatenate Test.",
            "Use provided Dev/Test unchanged. No invented development split or hyperparameter search.",
        ],
        datasets={},
        evaluation={},
        hashes={},
    )
    for name, path in [("train", train_path), ("dev", dev_path), ("test", test_path)]:
        if path is None:
            continue
        path = Path(path)
        frame = training if name == "train" else read_split(path)
        metadata["datasets"][name] = dict(
            path=str(path), rows=len(frame), sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        )
        if name == "train":
            continue
        pred = model.predict(vectorizer.transform([preprocess_svm(t) for t in frame.comment]))
        cats = pred[:, :10].astype(int)
        sents = np.full(cats.shape, -1)
        for raw, label in SENTIMENTS.items():
            sents[(pred[:, 10:] == raw) & (cats == 1)] = SENTIMENT_INDEX[label]
        metadata["evaluation"][name] = scores(*targets(frame.label), cats, sents)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, obj in [("ML_Model", model), ("vectorizer_for_ML", vectorizer)]:
        payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        (output_dir / name).write_bytes(payload)
        metadata["hashes"][name] = hashlib.sha256(payload).hexdigest()
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("datasets/UIT-ViSFD/Train.csv"))
    parser.add_argument("--test", type=Path, default=Path("datasets/UIT-ViSFD/Test.csv"))
    parser.add_argument("--dev", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/svm-retrained"))
    args = parser.parse_args()
    try:
        metadata = train(args.train, args.output, args.test, args.dev)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
