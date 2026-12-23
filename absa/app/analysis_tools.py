"""CSV batches, model comparisons, distributions and explicit session exports."""

import json
import logging
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pandas as pd
import plotly.graph_objects as go

from absa.core.serving import (
    ASPECT_LABELS,
    MODELS,
    Prediction,
    canonical_model,
    predict,
    validate_request,
)

LOGGER = logging.getLogger(__name__)
MAX_BATCH_ROWS = 100
MAX_CSV_BYTES = 10 * 1024 * 1024
EXPORTS = TemporaryDirectory(prefix="absa-exports-")
COLUMNS = [
    "review_id",
    "review",
    "model",
    "aspect",
    "aspect_label",
    "detected",
    "sentiment",
    "sentiment_label",
    "aspect_score",
    "aspect_margin",
    "sentiment_score",
    "elapsed_seconds",
    "threshold",
    "truncated",
    "preprocessing",
    "score_method",
    "warnings",
    "error",
]
COMPARISON_HEADERS = [
    "Mô hình",
    "Khía cạnh",
    "Cảm xúc",
    "Điểm khía cạnh (%)",
    "Điểm cảm xúc (%)",
    "Thời gian (s)",
]


def percent(value):
    return None if value is None else round(value * 100, 2)


def prediction_records(result: Prediction, review, review_id=1):
    return [
        dict(
            review_id=review_id,
            review=review,
            model=result.model,
            aspect=row["aspect"],
            aspect_label=row["label"],
            detected=row["detected"],
            sentiment=row["sentiment"],
            sentiment_label=row["sentiment_label"],
            aspect_score=row["aspect_score"],
            aspect_margin=row.get("aspect_margin"),
            sentiment_score=row["sentiment_score"],
            elapsed_seconds=round(result.elapsed, 6),
            threshold=result.threshold,
            truncated=result.truncated,
            preprocessing=result.preprocessing,
            score_method=result.score_method,
            warnings="; ".join(result.warnings),
            error="",
        )
        for row in result.aspects
    ]


def error_record(review, key, review_id, message):
    row = dict.fromkeys(COLUMNS)
    row.update(review_id=review_id, review=review, model=key, error=message)
    return row


def compare_records(review, models=None, review_id=1):
    keys = list(MODELS) if models is None else [canonical_model(key) for key in models]
    if not keys:
        raise ValueError("Hãy chọn ít nhất một mô hình.")
    validate_request(review, keys[0], None)
    records = []
    for key in dict.fromkeys(keys):
        try:
            records.extend(prediction_records(predict(review, key), review, review_id))
        except Exception as exc:
            # Retain successful models and expose one clear error per failed model.
            LOGGER.info("Model unavailable during comparison: %s (%s)", key, type(exc).__name__)
            from absa.core.serving import InferenceError

            message = (
                str(exc)
                if isinstance(exc, (ValueError, InferenceError))
                else "Lỗi suy luận; kiểm tra nhật ký máy chủ."
            )
            records.append(error_record(review, key, review_id, message))
    return records


def comparison_rows(records):
    rows = []
    seen = set()
    for row in records:
        pair = (row["review_id"], row["model"])
        if row.get("error"):
            rows.append([row["model"], row["error"], "—", None, None, None])
        elif row["detected"]:
            rows.append(
                [
                    row["model"],
                    row["aspect_label"],
                    row["sentiment_label"] or "Chưa gán nhãn",
                    percent(row["aspect_score"]),
                    percent(row["sentiment_score"]),
                    row["elapsed_seconds"],
                ]
            )
            seen.add(pair)
    for row in records:
        pair = (row["review_id"], row["model"])
        if not row.get("error") and pair not in seen:
            rows.append(
                [row["model"], "Chưa phát hiện khía cạnh", "—", None, None, row["elapsed_seconds"]]
            )
            seen.add(pair)
    return rows


def comparison_status(records):
    pairs = {(r["review_id"], r["model"]) for r in records}
    failed = {(r["review_id"], r["model"]) for r in records if r.get("error")}
    svm_methods = {
        row.get("score_method") for row in records if row["model"] == "SVM" and not row.get("error")
    }
    svm_note = (
        "SVM: ngưỡng Dev trên biên phân lớp; không cung cấp xác suất. "
        if "signed_svc_decision_margin" in svm_methods
        else "SVM: xác suất ước lượng Platt scaling, nhãn theo SVC.predict. "
        if "libsvm_platt_cv5" in svm_methods
        else "SVM gốc không cung cấp xác suất. "
        if None in svm_methods
        else ""
    )
    return (
        f"Đã xử lý {len(pairs) - len(failed)}/{len(pairs)} lượt đánh giá–mô hình. "
        + svm_note
        + "Ô điểm trống: chưa có điểm/nhãn hợp lệ. Điểm không phải độ chính xác của dự đoán."
    )


def read_batch_csv(filepath, text_column="comment"):
    if not filepath:
        raise ValueError("Hãy tải lên tệp CSV UTF-8 có cột nội dung đánh giá.")
    path = Path(filepath)
    if path.suffix.lower() != ".csv":
        raise ValueError("Chỉ hỗ trợ tệp .csv.")
    if path.stat().st_size > MAX_CSV_BYTES:
        raise ValueError("Tệp CSV tối đa 10 MB.")
    if not isinstance(text_column, str) or not text_column.strip():
        raise ValueError("Hãy nhập tên cột nội dung đánh giá.")
    try:
        frame = pd.read_csv(
            path, encoding="utf-8-sig", dtype=str, keep_default_na=False, nrows=MAX_BATCH_ROWS + 1
        )
    except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError("Không đọc được CSV. Dùng UTF-8 và dấu phẩy phân cách cột.") from exc
    if text_column not in frame:
        raise ValueError(
            f"CSV thiếu cột '{text_column}'. Các cột hiện có: {', '.join(frame.columns)}"
        )
    if frame.empty:
        raise ValueError("CSV không có đánh giá.")
    if len(frame) > MAX_BATCH_ROWS:
        raise ValueError(f"Mỗi lần xử lý tối đa {MAX_BATCH_ROWS} đánh giá; hãy chia nhỏ CSV.")
    return frame[text_column].tolist()


def process_batch(filepath, text_column, models):
    keys = list(dict.fromkeys(canonical_model(key) for key in (models or [])))
    if not keys:
        raise ValueError("Hãy chọn ít nhất một mô hình.")
    reviews = read_batch_csv(filepath, text_column)
    records = []
    for i, review in enumerate(reviews, 1):
        try:
            records.extend(compare_records(review, keys, i))
        except ValueError as exc:
            records.extend(error_record(review, key, i, str(exc)) for key in keys)
    return records


def distribution_frame(records):
    counts = Counter(
        (r["model"], r["aspect"], r["sentiment"] or "Unassigned")
        for r in records
        if r.get("detected") and not r.get("error")
    )
    return pd.DataFrame(
        [
            [model, aspect, sentiment, count]
            for (model, aspect, sentiment), count in sorted(counts.items())
        ],
        columns=["model", "aspect", "sentiment", "count"],
    )


def distribution_plot(records):
    frame = distribution_frame(records)
    figure = go.Figure()
    colors = {
        "Neutral": "#64748b",
        "Negative": "#e11d48",
        "Positive": "#059669",
        "Unassigned": "#d97706",
    }
    shown_sentiments = set()
    for model in frame["model"].unique():
        for rank, (sentiment, color) in enumerate(colors.items()):
            subset = frame[(frame.model == model) & (frame.sentiment == sentiment)]
            if subset.empty:
                continue
            figure.add_bar(
                name=sentiment,
                x=subset.aspect.tolist(),
                y=subset["count"].tolist(),
                marker_color=color,
                legendgroup=sentiment,
                legendrank=rank,
                showlegend=sentiment not in shown_sentiments,
                offsetgroup=model,
                meta=model,
                hovertemplate="%{meta}<br>%{x}<br>%{fullData.name}: %{y}<extra></extra>",
            )
            shown_sentiments.add(sentiment)
    figure.update_layout(
        barmode="stack",
        title="Phân bố cảm xúc theo khía cạnh và mô hình",
        xaxis_title="Khía cạnh",
        yaxis_title="Số lượt dự đoán",
        template="plotly_white",
        height=440,
        margin=dict(l=45, r=15, t=55, b=90),
    )
    figure.update_xaxes(categoryorder="array", categoryarray=list(ASPECT_LABELS))
    figure.update_yaxes(
        rangemode="tozero", dtick=1 if frame.empty or frame["count"].max() < 10 else None
    )
    return figure


def export_records(records, file_format="csv"):
    if not records:
        return None
    path = Path(EXPORTS.name) / f"absa-{uuid4().hex}.{file_format}"
    if file_format == "json":
        path.write_text(
            json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
    elif file_format == "csv":
        frame = pd.DataFrame(records, columns=COLUMNS)
        # Preserve the raw value in JSON; quote spreadsheet formula prefixes only in CSV.
        for col in frame.select_dtypes(include=["object", "string"]):
            frame[col] = frame[col].map(
                lambda v: (
                    "'" + v
                    if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                    else v
                )
            )
        frame.to_csv(path, index=False, encoding="utf-8-sig")
    else:
        raise ValueError("Định dạng xuất không được hỗ trợ.")
    return str(path)


def export_single(details, review, file_format="csv"):
    if not details or "aspects" not in details:
        return None
    return export_records(prediction_records(Prediction(**details), review), file_format)
