"""Lazy, shared inference service for the UI and Python callers."""

import math
import os
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from threading import RLock
from time import perf_counter

MAX_CHARACTERS = 5000
MAX_TOKENS = 128
TOKENIZER_ID = "bkai-foundation-models/vietnamese-bi-encoder"
ROOT = Path(__file__).resolve().parent
_resource_lock = RLock()


@dataclass(frozen=True)
class ModelSpec:
    module: str
    network: str
    checkpoint: str
    threshold: float
    label: str
    description: str


MODELS = {
    "CAE": ModelSpec(
        "m_cae",
        "CAE1",
        "CAE_checkpoint41.pth",
        0.4,
        "CAE · Chia sẻ cảm xúc",
        "Attention theo khía cạnh, dùng chung bộ phân loại cảm xúc.",
    ),
    "LSTM Model": ModelSpec(
        "m_lstm",
        "Cae",
        "CAE_checkpoint50.pth",
        0.4,
        "BiLSTM",
        "LSTM hai chiều với bộ phân loại riêng cho từng khía cạnh.",
    ),
    "LSTM Attention model": ModelSpec(
        "demo_cvd",
        "ATAE_LSTM",
        "ATAE_checkpoint20.pth",
        0.25,
        "LSTM + Attention",
        "LSTM kết hợp attention để tổng hợp biểu diễn đánh giá.",
    ),
    "CAE without share": ModelSpec(
        "m_cae_wo_share",
        "Cae",
        "CAE_woshare_checkpoint20.pth",
        0.25,
        "CAE · Cảm xúc riêng biệt",
        "Bộ phân loại cảm xúc độc lập cho mỗi khía cạnh.",
    ),
}
ASPECT_LABELS = {
    "CAMERA": "Camera",
    "FEATURES": "Tính năng",
    "BATTERY": "Pin",
    "PERFORMANCE": "Hiệu năng",
    "DESIGN": "Thiết kế",
    "GENERAL": "Tổng quan",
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
    token_count: int
    threshold: float


@lru_cache(maxsize=1)
def get_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        os.environ.get("ABSA_TOKENIZER_PATH", TOKENIZER_ID),
        trust_remote_code=False,
    )


@lru_cache(maxsize=len(MODELS))
def _load_model(key):
    import torch

    spec = MODELS[key]
    checkpoint = Path(os.environ.get("ABSA_MODEL_DIR", ROOT)) / spec.checkpoint
    if not checkpoint.is_file():
        raise InferenceError(
            f"Thiếu tệp mô hình {spec.checkpoint}. Hãy đặt tệp vào thư mục mô hình."
        )
    module = import_module(spec.module)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    embedding_key = "embed.weight" if key == "LSTM Attention model" else "word_embedder.weight"
    weights = state[embedding_key]
    if key == "LSTM Attention model":
        model = module.ATAE_LSTM(torch.empty_like(weights))
    else:
        embedding = torch.nn.Embedding(*weights.shape)
        model = getattr(module, spec.network)(embedding, module.aspect2idx, module.sentiment2idx)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, module, device, weights.shape[0]


def validate_request(comment, model_choice, threshold):
    if not isinstance(model_choice, str) or model_choice not in MODELS:
        raise ValueError("Vui lòng chọn một mô hình có trong danh sách.")
    if not isinstance(comment, str) or not comment.strip():
        raise ValueError("Hãy nhập một đánh giá để bắt đầu phân tích.")
    if len(comment) > MAX_CHARACTERS:
        raise ValueError(
            f"Mỗi đánh giá tối đa {MAX_CHARACTERS:,} ký tự. Hãy chia thành các đoạn ngắn hơn."
        )
    if not any(character.isalpha() for character in comment):
        raise ValueError("Đánh giá cần có nội dung bằng chữ, không chỉ số hoặc ký hiệu.")
    if threshold is None:
        return MODELS[model_choice].threshold
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0.05 <= threshold <= 0.95
    ):
        raise ValueError("Ngưỡng phát hiện phải nằm trong khoảng 0,05 đến 0,95.")
    return float(threshold)


def predict(comment, model_choice="CAE", threshold=None):
    threshold = validate_request(comment, model_choice, threshold)
    start = perf_counter()
    import torch

    from data import preprocess_text

    normalized = preprocess_text(comment)
    if not normalized:
        raise ValueError("Không tìm thấy nội dung có thể phân tích trong đánh giá.")
    try:
        # One tokenizer and one instance per checkpoint; serialize first loads.
        with _resource_lock:
            tokenizer = get_tokenizer()
            model, module, device, vocab_size = _load_model(model_choice)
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
                "Văn bản chứa token không được checkpoint hỗ trợ. Hãy kiểm tra đúng tokenizer của mô hình."
            )
        # Preserve padding and pooling used by the trained checkpoints.
        with torch.inference_mode():
            if model_choice == "LSTM Attention model":
                output = model(tokens, threshold=threshold)
            else:
                output = model(
                    tokens,
                    labels=None,
                    mask=encoding["attention_mask"].to(device),
                    threshold=threshold,
                )
    except InferenceError:
        raise
    except OSError as exc:
        raise InferenceError(
            "Không tải được tokenizer hoặc mô hình. Lần chạy đầu cần kết nối Internet; "
            "khi chạy ngoại tuyến, hãy đặt ABSA_TOKENIZER_PATH tới tokenizer đã tải."
        ) from exc
    except (RuntimeError, KeyError, ValueError) as exc:
        raise InferenceError(
            "Không thể chạy mô hình. Hãy kiểm tra checkpoint và phiên bản thư viện theo README."
        ) from exc

    aspects = []
    for index in range(len(module.aspect2idx)):
        aspect = module.idx2aspect[index]
        probabilities = output["sentiment_scores"][0, index].cpu()
        sentiment = module.idx2sentiment[int(probabilities.argmax())]
        aspects.append(
            {
                "aspect": aspect,
                "label": ASPECT_LABELS[aspect],
                "detected": bool(output["pred_category"][0, index]),
                "aspect_score": float(output["aspect_scores"][0, index]),
                "sentiment": sentiment,
                "sentiment_label": SENTIMENT_LABELS[sentiment],
                "sentiment_score": float(probabilities.max()),
            }
        )
    return Prediction(
        model_choice,
        normalized,
        aspects,
        perf_counter() - start,
        token_count > MAX_TOKENS,
        token_count,
        threshold,
    )


def format_legacy_result(result):
    return "\n".join(
        f"{row['aspect']}: {row['sentiment']}" for row in result.aspects if row["detected"]
    )
