"""Published project results, kept separate from measured checkpoint diagnostics."""

import json
from pathlib import Path

import plotly.graph_objects as go

REPORTED_RESULTS = [
    ["SVM", 75.20, 55.20],
    ["LSTM Raw", 78.15, 60.22],
    ["LSTM + Attention", 87.79, 70.58],
    ["Joint Model Share", 91.10, 69.35],
    ["Joint Model w/o Share", 93.40, 71.60],
]
SOURCE_NOTE = (
    "**Kết quả thực nghiệm được báo cáo** — Group26_Report (1).pdf, mục 4.4, "
    "bảng 3, trang 13; AIIII.pptx, slide 39. Đây không phải điểm vừa đo bởi app. "
    "Chưa xác minh các checkpoint hiện tại tái lập được những điểm này."
)


def performance_plot():
    figure = go.Figure()
    for index, name, color in [(1, "ACD F1 (%)", "#0d9488"), (2, "SC F1 (%)", "#475569")]:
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
        title="Kết quả được báo cáo: ACD và SC",
        yaxis=dict(title="Macro F1 (%)", range=[0, 105]),
        margin=dict(l=45, r=15, t=55, b=95),
        legend=dict(orientation="h"),
    )
    return figure


def measured_results():
    path = Path(__file__).resolve().parent / "evaluations" / "checkpoint_evaluation.json"
    if not path.is_file():
        return [], "Chưa có kết quả đánh giá checkpoint được lưu. Xem MODEL_AUDIT.md."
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
