"""Reconstruct the source BoW + 20 RBF SVC outputs, with train-only fitting."""

import argparse
import hashlib
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.multioutput import MultiOutputClassifier
from sklearn.svm import SVC

from absa.core.evaluation import SENTIMENT_INDEX, scores, targets
from absa.core.preprocessing import preprocess_svm
from absa.models.svm import ASPECTS, SENTIMENTS
from training.data import ensure_disjoint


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


def train(
    train_path, output_dir, test_path=None, dev_path=None, *, probability=False, seed=42, jobs=1
):
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(
            "Thư mục đầu ra đã có dữ liệu. Chọn thư mục mới để giữ nguyên mô hình gốc."
        )
    training = read_split(train_path)
    if dev_path is not None:
        ensure_disjoint(training, read_split(dev_path), preprocess_svm)
    y = svm_targets(training.label)
    if any(len(np.unique(y[:, i])) < 2 for i in range(20)):
        raise ValueError(
            "Tập train phải có ít nhất hai lớp cho từng classifier trong 20 đầu ra SVC."
        )
    if probability and any(np.unique(y[:, i], return_counts=True)[1].min() < 5 for i in range(20)):
        raise ValueError(
            "Ước lượng xác suất 5-fold cần ít nhất 5 mẫu mỗi lớp trong từng classifier."
        )
    vectorizer = CountVectorizer(max_features=10000)
    x = vectorizer.fit_transform([preprocess_svm(t) for t in training.comment])
    model = MultiOutputClassifier(
        SVC(C=10, gamma=0.01, kernel="rbf", probability=probability, random_state=seed),
        n_jobs=jobs,
    )
    started = perf_counter()
    print(
        f"Fitting 20 RBF SVCs on {len(training)} Train reviews; probability={probability}.",
        flush=True,
    )
    model.fit(x, y)
    model.n_jobs = 1  # Keep interactive single-review inference inexpensive.
    print(
        f"Fit completed in {perf_counter() - started:.1f}s. Evaluating separate splits…", flush=True
    )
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
        classifier=f"MultiOutputClassifier(SVC(C=10, gamma=0.01, kernel='rbf', probability={probability}, random_state={seed}))",
        probability=probability,
        probability_method="libsvm_platt_cv5" if probability else None,
        random_state=seed,
        training_jobs=jobs,
        fit_seconds=round(perf_counter() - started, 3),
        decisions=[
            "Preserve source 20 independent SVC outputs including sentiment -1.",
            "Fit vocabulary and all classifiers on Train only; do not concatenate Test.",
            "Use provided Dev/Test unchanged. No invented development split or hyperparameter search.",
            "SVC.predict decisions are retained; scores correspond to the selected class, not necessarily probability argmax.",
            "Probability sigmoid/coupling is fitted internally by libsvm on Train-only folds; Test is not used for calibration."
            if probability
            else "No probability estimation requested.",
        ],
        datasets={},
        evaluation={},
        hashes={},
    )
    history = [dict(stage="fit", samples=len(training), seconds=metadata["fit_seconds"])]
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
        ensure_disjoint(training, frame, preprocess_svm)
        evaluation_started = perf_counter()
        pred = model.predict(vectorizer.transform([preprocess_svm(t) for t in frame.comment]))
        cats = pred[:, :10].astype(int)
        sents = np.full(cats.shape, -1)
        for raw, label in SENTIMENTS.items():
            sents[(pred[:, 10:] == raw) & (cats == 1)] = SENTIMENT_INDEX[label]
        metadata["evaluation"][name] = scores(*targets(frame.label), cats, sents)
        history.append(
            dict(
                stage=name,
                samples=len(frame),
                seconds=perf_counter() - evaluation_started,
                **metadata["evaluation"][name],
            )
        )
        print(f"{name}: {metadata['evaluation'][name]}", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, obj in [("ML_Model", model), ("vectorizer_for_ML", vectorizer)]:
        payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        (output_dir / name).write_bytes(payload)
        metadata["hashes"][name] = hashlib.sha256(payload).hexdigest()
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    )
    pd.DataFrame(history).to_csv(output_dir / "fit_log.csv", index=False)
    (output_dir / "fit_log.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n"
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/datasets/UIT-ViSFD/Train.csv"))
    parser.add_argument(
        "--test", type=Path, help="Optional final evaluation only; requires --final-test"
    )
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--dev", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/artifacts/svm-retrained"))
    parser.add_argument(
        "--probability", action="store_true", help="Enable Train-only libsvm probability estimation"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--jobs", type=int, default=1, help="Independent SVC fits to run in parallel"
    )
    args = parser.parse_args()
    if args.test and not args.final_test:
        parser.error(
            "Test is reserved for final evaluation. Prefer evaluate_trained.py after freezing Dev choices."
        )
    try:
        metadata = train(
            args.train,
            args.output,
            args.test,
            args.dev,
            probability=args.probability,
            seed=args.seed,
            jobs=args.jobs,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
