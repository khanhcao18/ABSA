"""Web inference using the exact evaluated baseline runs and frozen Dev thresholds."""

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from threading import RLock
from time import perf_counter

from absa.core.inference import (
    ASPECT_LABELS,
    _aspect_row,
)
from absa.core.inference import MAX_CHARACTERS as MAX_CHARACTERS
from absa.core.inference import (
    InferenceError as InferenceError,
)
from absa.core.inference import (
    Prediction as Prediction,
)
from absa.core.inference import (
    canonical_model as canonical_model,
)
from absa.core.inference import validate_request as validate_legacy_request
from absa.paths import ROOT

MANIFEST_PATH = ROOT / "absa/app/baselines.json"
MANIFEST = json.loads(MANIFEST_PATH.read_text())
_lock = RLock()


@dataclass(frozen=True)
class ServingSpec:
    label: str
    description: str
    threshold: float
    preprocessing: str


DESCRIPTIONS = {
    "SVM": "BoW và SVM RBF, huấn luyện trên Train mở rộng. Ngưỡng khía cạnh chọn trên Dev.",
    "LSTM Raw": "BiLSTM và mean pooling có mask padding. Trọng số mới, ngưỡng chọn trên Dev.",
    "LSTM + Attention": "LSTM và attention có mask padding. Trọng số mới, ngưỡng chọn trên Dev.",
    "Joint Model Share": "Joint attention với bộ phân loại cảm xúc dùng chung giữa các khía cạnh.",
    "Joint Model w/o Share": "Joint attention với bộ phân loại cảm xúc riêng cho từng khía cạnh.",
}
MODELS = {
    key: ServingSpec(key, DESCRIPTIONS[key], record["threshold"], record["preprocessing"])
    for key, record in MANIFEST["models"].items()
}


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=len(MODELS))
def _load_predictor(key):
    # Imports remain lazy so building the UI never loads weights or tokenizers.
    import torch

    from absa.experiment01.predictors import NeuralPredictor, SVMPredictor

    record = MANIFEST["models"][key]
    run = ROOT / record["run"]
    for relative, expected in MANIFEST["pipeline_hashes"].items():
        if _digest(ROOT / relative) != expected:
            raise InferenceError(f"Pipeline đã thay đổi so với bản đánh giá: {relative}.")
    for relative, expected in record["files"].items():
        path = run / relative
        if not path.is_file():
            raise InferenceError(f"Thiếu tài nguyên cho {key}: {path.relative_to(ROOT)}.")
        if _digest(path) != expected:
            raise InferenceError(f"Tài nguyên không khớp bản đánh giá của {key}: {relative}.")
    torch.set_num_threads(1)
    predictor = SVMPredictor(run) if record["kind"] == "svm" else NeuralPredictor(run)
    if predictor.config["preprocessing"] != record["preprocessing"]:
        raise InferenceError("Tiền xử lý không khớp bản đánh giá.")
    if record["kind"] == "neural" and (
        predictor.metadata["epoch"] != record["epoch"]
        or predictor.config["padding_semantics"] != record["padding_semantics"]
        or predictor.config["max_tokens"] != record["max_tokens"]
    ):
        raise InferenceError("Cấu hình checkpoint không khớp bản đánh giá.")
    return predictor


def validate_request(comment, model_choice, threshold):
    key = canonical_model(model_choice)
    validate_legacy_request(comment, key, threshold)
    if key == "SVM" and threshold is not None:
        raise ValueError("SVM dùng ngưỡng biên phân lớp đã chọn trên Dev.")
    return MODELS[key].threshold if threshold is None else float(threshold)


def predict(comment, model_choice="Joint Model Share", threshold=None):
    key = canonical_model(model_choice)
    selected_threshold = validate_request(comment, key, threshold)
    started = perf_counter()
    try:
        import numpy as np
        from threadpoolctl import threadpool_limits

        from absa.core.evaluation import SENTIMENT_INDEX
        from absa.training.data import transform_for

        with _lock, threadpool_limits(limits=1):
            predictor = _load_predictor(key)
            normalized = transform_for(key)(comment)
            if not any(c.isalpha() for c in normalized):
                raise ValueError("Không tìm thấy nội dung có thể phân tích trong đánh giá.")
            # Raw text is passed exactly once through the evaluation predictor's own transform.
            result = predictor.predict([comment], batch_size=1)
            scores, raw = result["aspect_scores"], result["raw_sentiments"]
            probabilities = result["sentiment_scores"]
            if scores.shape != (1, 10) or raw.shape != (1, 10) or not np.isfinite(scores).all():
                raise InferenceError("Mô hình trả về điểm không hữu hạn hoặc sai số lượng nhãn.")
            if probabilities is not None and (
                probabilities.shape != (1, 10, 3) or not np.isfinite(probabilities).all()
            ):
                raise InferenceError("Mô hình trả về điểm cảm xúc không hợp lệ.")
            token_count = None
            truncated = False
            if key != "SVM":
                token_count = len(predictor.tokenizer(normalized, truncation=False)["input_ids"])
                truncated = token_count > predictor.config["max_tokens"]
            labels = list(SENTIMENT_INDEX)
            rows, warnings = [], []
            for i, aspect in enumerate(ASPECT_LABELS):
                detected = bool(scores[0, i] >= selected_threshold)
                index = int(raw[0, i])
                if index not in (-1, 0, 1, 2):
                    raise InferenceError("Mô hình trả về mã cảm xúc không hợp lệ.")
                sentiment = labels[index] if detected and index >= 0 else None
                confidence = (
                    float(probabilities[0, i, index])
                    if detected and index >= 0 and probabilities is not None
                    else None
                )
                row = _aspect_row(
                    aspect,
                    detected,
                    sentiment,
                    None if key == "SVM" else float(scores[0, i]),
                    confidence,
                )
                row["aspect_margin"] = float(scores[0, i]) if key == "SVM" else None
                rows.append(row)
                if detected and index < 0:
                    warnings.append(
                        f"{ASPECT_LABELS[aspect]}: phát hiện khía cạnh nhưng chưa gán cảm xúc."
                    )
            return Prediction(
                key,
                normalized,
                rows,
                perf_counter() - started,
                truncated,
                token_count,
                selected_threshold,
                MODELS[key].preprocessing,
                warnings,
                "signed_svc_decision_margin" if key == "SVM" else "sigmoid_softmax",
            )
    except InferenceError:
        raise
    except (
        OSError,
        ImportError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        EOFError,
    ) as exc:
        raise InferenceError(f"Không thể chạy {key} với trọng số đã đánh giá: {exc}") from exc


def model_status(verify=False):
    rows = []
    for key, record in MANIFEST["models"].items():
        missing = [
            relative
            for relative in record["files"]
            if not (ROOT / record["run"] / relative).is_file()
        ]
        available = not missing
        reason = "Thiếu " + ", ".join(missing) if missing else "Đủ tệp; chưa kiểm tra suy luận."
        if available and verify:
            try:
                predict("Camera chụp đẹp nhưng pin yếu.", key)
                reason = "Đã nạp trọng số mới và chạy suy luận thực tế."
            except Exception as exc:
                available, reason = False, str(exc)
        rows.append(
            dict(model=key, available=available, verified=verify and available, reason=reason)
        )
    return rows
