"""Persisted RBF SVM and fitted BoW with their original 20-output label order."""

import hashlib
import json
import os
import pickle
from functools import lru_cache

from absa.core.preprocessing import preprocess_svm
from absa.paths import ROOT, resolve_path

ASPECTS = (
    "BATTERY",
    "CAMERA",
    "DESIGN",
    "FEATURES",
    "GENERAL",
    "PERFORMANCE",
    "PRICE",
    "SCREEN",
    "SER&ACC",
    "STORAGE",
)
SENTIMENTS = {0: "Neutral", 1: "Negative", 2: "Positive"}


def artifact_dir():
    return resolve_path(os.environ.get("ABSA_SVM_DIR", ROOT / "data/artifacts" / "svm-probability"))


@lru_cache(maxsize=2)
def load_svm(directory=None):
    import sklearn
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.multioutput import MultiOutputClassifier
    from sklearn.svm import SVC

    directory = resolve_path(directory) if directory else artifact_dir()
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata["sklearn_version"] != sklearn.__version__:
        raise ValueError("SVM cần đúng phiên bản scikit-learn trong requirements.txt.")
    if metadata["aspects"] != list(ASPECTS) or metadata["sentiments"] != {
        str(k): v for k, v in SENTIMENTS.items()
    }:
        raise ValueError("Thứ tự nhãn SVM không tương thích.")
    if metadata["preprocessing"] != "svm-training-v1":
        raise ValueError("Pipeline tiền xử lý SVM không được hỗ trợ.")
    objects = []
    for name in ("ML_Model", "vectorizer_for_ML"):
        payload = (directory / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != metadata["hashes"][name]:
            raise ValueError(f"Kiểm tra toàn vẹn SVM thất bại: {name}.")
        # Administrator-supplied artifacts only; uploads never reach this path.
        objects.append(pickle.loads(payload))
    model, vectorizer = objects
    if not isinstance(model, MultiOutputClassifier) or not isinstance(vectorizer, CountVectorizer):
        raise ValueError("Cần MultiOutputClassifier và CountVectorizer đã huấn luyện.")
    if len(model.estimators_) != 20 or model.n_features_in_ != len(vectorizer.vocabulary_):
        raise ValueError("Số nhãn hoặc chiều vectorizer không khớp SVM.")
    for i, estimator in enumerate(model.estimators_):
        if not isinstance(estimator, SVC) or (estimator.C, estimator.gamma, estimator.kernel) != (
            10,
            0.01,
            "rbf",
        ):
            raise ValueError("SVM không khớp C=10, gamma=0.01, kernel=rbf.")
        allowed = {0, 1} if i < 10 else {-1, 0, 1, 2}
        if not set(estimator.classes_).issubset(allowed):
            raise ValueError("Nhãn classifier SVM không hợp lệ.")
    probability_flags = {estimator.probability for estimator in model.estimators_}
    if probability_flags != {bool(metadata.get("probability", False))}:
        raise ValueError("Cấu hình xác suất SVM không khớp metadata.")
    if True in probability_flags and (
        metadata.get("probability_method") != "libsvm_platt_cv5"
        or any(not estimator.probA_.size for estimator in model.estimators_)
    ):
        raise ValueError("SVM chưa có tham số hiệu chuẩn xác suất tương thích.")
    return model, vectorizer, metadata


def _predict_inputs(texts):
    model, vectorizer, metadata = load_svm(str(artifact_dir()))
    normalized = [preprocess_svm(text) for text in texts]
    if any(not any(c.isalpha() for c in text) for text in normalized):
        raise ValueError("Không tìm thấy nội dung có thể phân tích trong đánh giá.")
    features = vectorizer.transform(normalized)
    decisions = model.predict(features)
    if decisions.shape != (len(texts), 20):
        raise ValueError("SVM trả về số lượng nhãn không hợp lệ.")
    return model, features, metadata, decisions, normalized


def predict_svm(texts):
    """Preserve SVC.predict decisions, independently of probability argmax."""
    _, _, _, decisions, normalized = _predict_inputs(texts)
    return decisions, normalized


def predict_svm_with_scores(texts):
    """P(aspect present), and P(the predicted sentiment) with original class mapping."""
    import numpy as np

    model, features, metadata, decisions, normalized = _predict_inputs(texts)
    aspect_scores = [[None] * 10 for _ in texts]
    sentiment_scores = [[None] * 10 for _ in texts]
    if metadata.get("probability", False):
        probabilities = model.predict_proba(features)
        if len(probabilities) != 20:
            raise ValueError("SVM trả về sai số lượng phân bố xác suất.")
        for i, (estimator, distribution) in enumerate(
            zip(model.estimators_, probabilities, strict=True)
        ):
            if (
                distribution.shape != (len(texts), len(estimator.classes_))
                or not np.isfinite(distribution).all()
                or np.any(distribution < 0)
                or np.any(distribution > 1)
                or not np.allclose(distribution.sum(axis=1), 1, atol=1e-6)
            ):
                raise ValueError("SVM trả về phân bố xác suất không hợp lệ.")
            classes = estimator.classes_.tolist()
            if i < 10:
                for j in range(len(texts)):
                    aspect_scores[j][i] = float(distribution[j, classes.index(1)])
            else:
                k = i - 10
                for j in range(len(texts)):
                    label = int(decisions[j, i])
                    if decisions[j, k] == 1 and label in SENTIMENTS:
                        sentiment_scores[j][k] = float(distribution[j, classes.index(label)])
    return dict(
        decisions=decisions,
        normalized=normalized,
        aspect_scores=aspect_scores,
        sentiment_scores=sentiment_scores,
        probability_method=metadata.get("probability_method"),
    )


def infer_ML_model(text):
    from absa.core.inference import format_legacy_result, predict

    return format_legacy_result(predict(text, "SVM"))
