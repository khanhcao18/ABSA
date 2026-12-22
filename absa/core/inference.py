"""One interface for five independently loaded, checkpoint-compatible ABSA models."""

import math
import os
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import import_module
from threading import RLock
from time import perf_counter

from absa.paths import CHECKPOINT_DIR, ROOT, resolve_path

MAX_CHARACTERS = 5000
MAX_TOKENS = 128
TOKENIZER_ID = "bkai-foundation-models/vietnamese-bi-encoder"
TOKENIZER_REVISION = "84f9d9ada0d1a3c37557398b9ae9fcedcdf40be0"

_resource_lock = RLock()


@dataclass(frozen=True)
class ModelSpec:
    module: str
    network: str
    checkpoint: str
    threshold: float | None
    label: str
    description: str
    preprocessing: str = "neural-original-v1"


MODELS = {
    "SVM": ModelSpec(
        "absa.models.svm",
        "MultiOutputClassifier",
        "data/artifacts/svm-probability/ML_Model",
        None,
        "SVM",
        "Bag-of-words 10.000 đặc trưng; 20 SVC RBF (C=10, gamma=0,01). "
        "Bản huấn luyện lại trên Train có xác suất ước lượng bằng Platt scaling; "
        "quyết định nhãn vẫn theo SVC.predict. Classifier cảm xúc có thể chưa gán nhãn.",
        "svm-training-v1",
    ),
    "LSTM Raw": ModelSpec(
        "absa.models.lstm",
        "Cae",
        "CAE_checkpoint50.pth",
        0.4,
        "LSTM Raw",
        "Baseline gốc: embedding 150 chiều → BiLSTM 75 mỗi hướng → mean pooling "
        "→ bộ phân loại riêng cho 10 khía cạnh. Khác sơ đồ slide 24: "
        "checkpoint gốc không có Conv1D và pooling average/max kép.",
    ),
    "LSTM + Attention": ModelSpec(
        "absa.models.attention",
        "ATAE_LSTM",
        "ATAE_checkpoint20.pth",
        0.25,
        "LSTM + Attention",
        "Embedding 300 chiều → LSTM 128 → attention song tuyến tính với query học được. "
        "Code gốc không nối aspect embedding như ATAE trong phần lý thuyết report.",
        "attention-training-v1",
    ),
    "Joint Model Share": ModelSpec(
        "absa.models.joint_share",
        "CAE1",
        "CAE_checkpoint41.pth",
        0.4,
        "Joint Model Share",
        "Embedding 150 chiều + BiLSTM; aspect attention và sentiment attention "
        "ở hai tầng; một bộ phân loại cảm xúc dùng chung cho mọi khía cạnh.",
    ),
    "Joint Model w/o Share": ModelSpec(
        "absa.models.joint_without_share",
        "Cae",
        "CAE_woshare_checkpoint20.pth",
        0.25,
        "Joint Model w/o Share",
        "Joint attention với 10 bộ phân loại cảm xúc riêng. Dropout trong code là 0,2; "
        "chưa xác minh lịch sử huấn luyện của checkpoint này.",
    ),
}
NEURAL_MODELS = {key: spec for key, spec in MODELS.items() if key != "SVM"}
ALIASES = {
    "CAE": "Joint Model Share",
    "LSTM Model": "LSTM Raw",
    "LSTM Attention model": "LSTM + Attention",
    "CAE without share": "Joint Model w/o Share",
}
ASPECT_LABELS = {
    "BATTERY": "Pin",
    "CAMERA": "Camera",
    "DESIGN": "Thiết kế",
    "FEATURES": "Tính năng",
    "GENERAL": "Tổng quan",
    "PERFORMANCE": "Hiệu năng",
    "PRICE": "Giá cả",
    "SCREEN": "Màn hình",
    "SER&ACC": "Dịch vụ & phụ kiện",
    "STORAGE": "Bộ nhớ",
}
SENTIMENT_LABELS = {"Positive": "Tích cực", "Neutral": "Trung tính", "Negative": "Tiêu cực"}


class InferenceError(RuntimeError):
    """An actionable resource or inference error safe to display in the UI."""


@dataclass
class Prediction:
    model: str
    normalized_text: str
    aspects: list
    elapsed: float
    truncated: bool
    token_count: int | None
    threshold: float | None
    preprocessing: str = "neural-original-v1"
    warnings: list[str] = field(default_factory=list)
    score_method: str | None = "sigmoid_softmax"


def canonical_model(key):
    if not isinstance(key, str):
        raise ValueError("Vui lòng chọn một mô hình có trong danh sách.")
    key = ALIASES.get(key, key)
    if key not in MODELS:
        raise ValueError("Vui lòng chọn một mô hình có trong danh sách.")
    return key


@lru_cache(maxsize=1)
def get_tokenizer():
    from transformers import AutoTokenizer

    local = os.environ.get("ABSA_TOKENIZER_PATH")
    for bundled in (
        ROOT / "data/tokenizers/bkai-vietnamese-bi-encoder",
        ROOT / ".cache/tokenizer",
    ):
        if not local and (bundled / "tokenizer_config.json").is_file():
            local = str(bundled)
    return AutoTokenizer.from_pretrained(
        local or TOKENIZER_ID,
        use_fast=False,
        trust_remote_code=False,
        **({"local_files_only": True} if local else {"revision": TOKENIZER_REVISION}),
    )


@lru_cache(maxsize=len(NEURAL_MODELS))
def _load_model(key):
    import torch

    from absa.models.padding import LEGACY_PADDING

    key = canonical_model(key)
    if key not in NEURAL_MODELS:
        raise InferenceError("SVM dùng loader và vectorizer riêng.")
    spec = MODELS[key]
    checkpoint = resolve_path(os.environ.get("ABSA_MODEL_DIR", CHECKPOINT_DIR)) / spec.checkpoint
    if not checkpoint.is_file():
        raise InferenceError(
            f"Thiếu tệp mô hình {spec.checkpoint}. Hãy đặt tệp vào thư mục mô hình."
        )
    module = import_module(spec.module)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    embedding_key = "embed.weight" if key == "LSTM + Attention" else "word_embedder.weight"
    weights = state[embedding_key]
    if key == "LSTM + Attention":
        model = module.ATAE_LSTM(torch.empty_like(weights), padding_semantics=LEGACY_PADDING)
    else:
        embedding = torch.nn.Embedding(*weights.shape)
        model = getattr(module, spec.network)(
            embedding,
            module.aspect2idx,
            module.sentiment2idx,
            padding_semantics=LEGACY_PADDING,
        )
    model.load_state_dict(state, strict=True)
    if set(module.aspect2idx) != set(ASPECT_LABELS) or set(module.sentiment2idx) != set(
        SENTIMENT_LABELS
    ):
        raise InferenceError("Bộ nhãn mô hình không tương thích với 10 khía cạnh và 3 cảm xúc.")
    model.to(device).eval()
    return model, module, device, weights.shape[0]


def validate_request(comment, model_choice, threshold):
    key = canonical_model(model_choice)
    if not isinstance(comment, str) or not comment.strip():
        raise ValueError("Hãy nhập một đánh giá để bắt đầu phân tích.")
    if len(comment) > MAX_CHARACTERS:
        raise ValueError(
            f"Mỗi đánh giá tối đa {MAX_CHARACTERS:,} ký tự. Hãy chia thành các đoạn ngắn hơn."
        )
    if not any(character.isalpha() for character in comment):
        raise ValueError("Đánh giá cần có nội dung bằng chữ, không chỉ số hoặc ký hiệu.")
    if threshold is not None and (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0.05 <= threshold <= 0.95
    ):
        raise ValueError("Ngưỡng phát hiện phải nằm trong khoảng 0,05 đến 0,95.")
    if key == "SVM":
        return None  # SVC.predict uses its learned decision boundary, not a probability slider.
    return MODELS[key].threshold if threshold is None else float(threshold)


def predict(comment, model_choice="Joint Model Share", threshold=None):
    key = canonical_model(model_choice)
    threshold = validate_request(comment, key, threshold)
    start = perf_counter()
    spec = MODELS[key]
    try:
        if key == "SVM":
            from absa.models.svm import ASPECTS, SENTIMENTS, predict_svm_with_scores

            with _resource_lock:
                svm = predict_svm_with_scores([comment])
            decisions = svm["decisions"]
            warnings = []
            aspects = []
            for i, aspect in enumerate(ASPECTS):
                detected = bool(decisions[0, i])
                sentiment = SENTIMENTS.get(int(decisions[0, i + 10])) if detected else None
                if detected and sentiment is None:
                    warnings.append(
                        f"{ASPECT_LABELS[aspect]}: SVM phát hiện khía cạnh nhưng chưa gán cảm xúc (-1)."
                    )
                aspects.append(
                    _aspect_row(
                        aspect,
                        detected,
                        sentiment,
                        svm["aspect_scores"][0][i],
                        svm["sentiment_scores"][0][i],
                    )
                )
            return Prediction(
                key,
                svm["normalized"][0],
                aspects,
                perf_counter() - start,
                False,
                None,
                None,
                spec.preprocessing,
                warnings,
                svm["probability_method"],
            )

        import torch

        from absa.core.preprocessing import preprocess_attention, preprocess_neural_original

        transform = (
            preprocess_attention if key == "LSTM + Attention" else preprocess_neural_original
        )
        normalized = transform(comment)
        if not any(c.isalpha() for c in normalized):
            raise ValueError("Không tìm thấy nội dung có thể phân tích trong đánh giá.")
        with _resource_lock:
            tokenizer = get_tokenizer()
            model, module, device, vocab_size = _load_model(key)
        if vocab_size not in (tokenizer.vocab_size, len(tokenizer)):
            raise InferenceError("Kích thước từ vựng tokenizer không khớp checkpoint.")
        token_count = len(tokenizer(normalized, add_special_tokens=True)["input_ids"])
        encoding = tokenizer(
            normalized,
            padding="max_length",
            truncation=True,
            max_length=MAX_TOKENS,
            return_tensors="pt",
        )
        tokens = encoding["input_ids"].to(device)
        if int(tokens.max()) >= vocab_size or int(tokens.min()) < 0:
            raise InferenceError(
                "Văn bản chứa token không được checkpoint hỗ trợ. Kiểm tra đúng tokenizer."
            )
        # This loader serves preserved weights-only checkpoints in legacy-v1.
        # New run loaders reconstruct masked-v2 from the saved training config.
        with torch.inference_mode():
            output = model(
                tokens,
                labels=None,
                mask=encoding["attention_mask"].to(device),
                threshold=threshold,
            )
        if (
            output["aspect_scores"].shape != (1, 10)
            or output["sentiment_scores"].shape != (1, 10, 3)
            or not torch.isfinite(output["aspect_scores"]).all()
            or not torch.isfinite(output["sentiment_scores"]).all()
        ):
            raise InferenceError("Mô hình trả về điểm không hữu hạn hoặc sai số lượng nhãn.")
        aspects = []
        for index in range(len(module.aspect2idx)):
            detected = bool(output["pred_category"][0, index])
            probabilities = output["sentiment_scores"][0, index].cpu()
            sentiment = module.idx2sentiment[int(probabilities.argmax())] if detected else None
            aspects.append(
                _aspect_row(
                    module.idx2aspect[index],
                    detected,
                    sentiment,
                    float(output["aspect_scores"][0, index]),
                    float(probabilities.max()) if detected else None,
                )
            )
        aspects.sort(key=lambda row: list(ASPECT_LABELS).index(row["aspect"]))
        return Prediction(
            key,
            normalized,
            aspects,
            perf_counter() - start,
            token_count > MAX_TOKENS,
            token_count,
            threshold,
            spec.preprocessing,
        )
    except InferenceError:
        raise
    except (OSError, ImportError) as exc:
        raise InferenceError(
            f"Không tải được tài nguyên cho {key}. Kiểm tra checkpoint, requirements.txt "
            "và ABSA_TOKENIZER_PATH (neural) hoặc ABSA_SVM_DIR (SVM)."
        ) from exc
    except (RuntimeError, KeyError, ValueError, TypeError, AttributeError, EOFError) as exc:
        raise InferenceError(f"Không thể chạy {key}: {exc}") from exc


def _aspect_row(aspect, detected, sentiment, aspect_score, sentiment_score):
    return {
        "aspect": aspect,
        "label": ASPECT_LABELS[aspect],
        "detected": detected,
        "aspect_score": aspect_score,
        "sentiment": sentiment,
        "sentiment_label": SENTIMENT_LABELS.get(sentiment),
        "sentiment_score": sentiment_score,
    }


def model_status(verify=False):
    """File checks stay cheap; verify=True actually runs a raw Vietnamese review."""
    from absa.models.svm import artifact_dir

    rows = []
    for key, spec in MODELS.items():
        if key == "SVM":
            required = [
                artifact_dir() / n for n in ("ML_Model", "vectorizer_for_ML", "metadata.json")
            ]
        else:
            required = [
                resolve_path(os.environ.get("ABSA_MODEL_DIR", CHECKPOINT_DIR)) / spec.checkpoint
            ]
        missing = [p.name for p in required if not p.is_file()]
        reason = "Thiếu " + ", ".join(missing) if missing else "Đủ tệp; chưa kiểm tra suy luận."
        available = not missing
        if available and verify:
            try:
                predict("Camera chụp đẹp nhưng pin yếu.", key)
                reason = "Đã nạp và chạy suy luận thực tế."
            except Exception as exc:
                available, reason = False, str(exc)
        rows.append(
            {
                "model": key,
                "available": available,
                "verified": verify and available,
                "reason": reason,
            }
        )
    return rows


def format_legacy_result(result):
    return "\n".join(
        f"{row['aspect']}: {row['sentiment'] or 'Unassigned'}"
        for row in result.aspects
        if row["detected"]
    )
