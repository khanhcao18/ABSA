"""Persisted RBF SVM and fitted BoW with their original 20-output label order."""

import hashlib
import json
import os
import pickle
from functools import lru_cache
from pathlib import Path

from preprocessing import preprocess_svm

ROOT = Path(__file__).resolve().parent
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
    return Path(os.environ.get("ABSA_SVM_DIR", ROOT / "artifacts" / "svm"))


@lru_cache(maxsize=2)
def load_svm(directory=None):
    import sklearn
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.multioutput import MultiOutputClassifier
    from sklearn.svm import SVC

    directory = Path(directory) if directory else artifact_dir()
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
    return model, vectorizer, metadata


def predict_svm(texts):
    """Raw decisions and normalized text; no manufactured probabilities."""
    model, vectorizer, _ = load_svm(str(artifact_dir()))
    normalized = [preprocess_svm(text) for text in texts]
    if any(not any(c.isalpha() for c in text) for text in normalized):
        raise ValueError("Không tìm thấy nội dung có thể phân tích trong đánh giá.")
    decisions = model.predict(vectorizer.transform(normalized))
    if decisions.shape != (len(texts), 20):
        raise ValueError("SVM trả về số lượng nhãn không hợp lệ.")
    return decisions, normalized


def infer_ML_model(text):
    from inference import format_legacy_result, predict

    return format_legacy_result(predict(text, "SVM"))
