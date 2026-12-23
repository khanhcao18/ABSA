"""Verified metrics for the served runs, separate from legacy diagnostics."""

import json

import plotly.graph_objects as go

from absa.core.serving import MANIFEST
from absa.paths import ROOT

REPORTED_RESULTS = [
    [key]
    + [
        round(record["metrics"][metric] * 100, 2)
        for metric in ("acd_micro_f1", "sc_gold_macro_f1", "pair_micro_f1")
    ]
    for key, record in MANIFEST["models"].items()
]
SOURCE_NOTE = (
    "**Kết quả Test của 5 baseline đang phục vụ:** cùng 2.217 review UIT-ViSFD. "
    "Checkpoint, tokenizer, tiền xử lý và ngưỡng Dev khớp bản đánh giá đã lưu. "
    "SC Gold Macro F1 tính cảm xúc trên các khía cạnh thật; Pair Micro F1 yêu cầu đúng cả khía cạnh và cảm xúc."
)


def performance_plot():
    figure = go.Figure()
    for index, name, color in [
        (1, "ACD Micro F1 (%)", "#0d9488"),
        (2, "SC Gold Macro F1 (%)", "#475569"),
        (3, "Pair Micro F1 (%)", "#b48445"),
    ]:
        values = [row[index] for row in REPORTED_RESULTS]
        figure.add_bar(
            name=name,
            x=[r[0] for r in REPORTED_RESULTS],
            y=values,
            text=[f"{v:.2f}%" for v in values],
            textposition="outside",
            marker_color=color,
        )
    figure.update_layout(
        barmode="group",
        template="plotly_white",
        height=430,
        title="5 baseline mới trên cùng tập Test",
        yaxis=dict(title="F1 (%)", range=[0, 105]),
        margin=dict(l=45, r=15, t=55, b=95),
        legend=dict(orientation="h"),
    )
    return figure


def measured_results():
    path = ROOT / "experiments/evaluations" / "checkpoint_evaluation.json"
    if not path.is_file():
        return [], "Chưa có kết quả đánh giá checkpoint được lưu. Xem docs/MODEL_AUDIT.md."
    try:
        payload = json.loads(path.read_text())
        rows = [
            [
                row["model"],
                row["samples"],
                row["acd_flat_macro_f1"],
                row["sc_flat_macro_with_absence_f1"],
                row["sc_gold_aspects_macro_f1"],
                row["evaluation_status"],
            ]
            for row in payload["models"]
        ]
        return rows, (
            "**Đo lại riêng trên Test.csv đi kèm; không phải tái lập bảng báo cáo.** "
            "ACD/SC phẳng dùng quy tắc flatten trong code gốc; SC phẳng tính cả lớp vắng mặt (-1). "
            "SC trên khía cạnh thật chỉ tính 3 cảm xúc ở vị trí nhãn thật có khía cạnh. "
            "SVM có xác suất là bản huấn luyện lại chỉ trên Train; "
            "bản SVM gốc có rò rỉ Train/Test và điểm của nó chỉ là chẩn đoán. "
            "Nguồn gốc tập huấn luyện của các checkpoint neural chưa được xác minh đầy đủ."
        )
    except (OSError, KeyError, TypeError, ValueError):
        return [], "Tệp đánh giá không hợp lệ; chạy lại evaluate.py."
