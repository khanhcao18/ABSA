"""Additional research tools within the existing Gradio design."""

import gradio as gr

from absa.app.analysis_tools import (
    COLUMNS,
    comparison_status,
    distribution_plot,
    export_records,
    process_batch,
)
from absa.app.performance import REPORTED_RESULTS, SOURCE_NOTE, measured_results, performance_plot
from absa.core.serving import MODELS, model_status


def batch_callback(filepath, text_column, models):
    try:
        records = process_batch(filepath, text_column, models)
        rows = [[row.get(c) for c in COLUMNS] for row in records]
        return rows, comparison_status(records), distribution_plot(records), records
    except (OSError, ValueError) as exc:
        return [], str(exc), distribution_plot([]), []


def refresh_availability(current):
    rows = model_status(verify=True)
    keys = [row["model"] for row in rows if row["verified"]]
    key = current if current in keys else next(iter(keys), None)
    table = [
        [row["model"], "Khả dụng" if row["verified"] else "Chưa khả dụng", row["reason"]]
        for row in rows
    ]
    spec = MODELS.get(key)
    return (
        gr.Dropdown(choices=keys, value=key, interactive=bool(keys)),
        gr.CheckboxGroup(choices=keys, value=keys),
        table,
        spec.description if spec else "Không có mô hình khả dụng; xem tình trạng bên dưới.",
        gr.Slider(
            value=spec.threshold if spec else 0.4,
            interactive=False,
        ),
        gr.Checkbox(value=False, interactive=bool(spec and key != "SVM")),
    )


def add_sections():
    with gr.Column(elem_classes="research-panel"):
        with gr.Tabs():
            with gr.Tab("CSV & phân bố cảm xúc"):
                gr.Markdown(
                    "### Phân tích và so sánh hàng loạt\n"
                    "Tải CSV UTF-8 (dấu phẩy phân cách), tối đa 100 đánh giá và 10 MB. "
                    "Mỗi dòng được chạy độc lập trên các mô hình đã chọn. Dòng lỗi được giữ trong kết quả."
                )
                with gr.Row():
                    upload = gr.File(label="Tệp đánh giá CSV", file_types=[".csv"], type="filepath")
                    column = gr.Textbox(label="Tên cột chứa đánh giá", value="comment")
                choices = gr.CheckboxGroup(
                    choices=list(MODELS), value=list(MODELS), label="Mô hình cần so sánh"
                )
                run = gr.Button("Phân tích CSV", variant="primary")
                status = gr.Markdown("Chưa có kết quả hàng loạt.")
                table = gr.Dataframe(
                    headers=COLUMNS,
                    value=[],
                    interactive=False,
                    type="array",
                    label="Toàn bộ quyết định theo đánh giá / mô hình / khía cạnh",
                    wrap=True,
                )
                chart = gr.Plot(label="Phân bố cảm xúc", value=distribution_plot([]))
                gr.Markdown(
                    "Biểu đồ chỉ đếm khía cạnh được phát hiện, tách theo mô hình. "
                    "Unassigned là chưa gán nhãn, không phải Neutral. CSV/JSON giữ cả khía cạnh vắng mặt."
                )
                state = gr.State([])
                with gr.Row():
                    fmt = gr.Radio(["csv", "json"], value="csv", label="Định dạng xuất")
                    export = gr.Button("Tạo tệp kết quả CSV/JSON")
                download = gr.File(label="Tải kết quả", interactive=False)
                event = run.click(
                    batch_callback,
                    [upload, column, choices],
                    [table, status, chart, state],
                    api_name="batch",
                    concurrency_id="inference",
                    concurrency_limit=1,
                )
                event.then(lambda: None, outputs=download, queue=False)
                export.click(export_records, [state, fmt], download, api_name="export_batch")
            with gr.Tab("Model Performance"):
                gr.Markdown("### Hiệu năng mô hình\n" + SOURCE_NOTE)
                gr.Dataframe(
                    headers=[
                        "Model",
                        "ACD Micro F1 (%)",
                        "SC Gold Macro F1 (%)",
                        "Pair Micro F1 (%)",
                    ],
                    value=REPORTED_RESULTS,
                    interactive=False,
                    datatype=["str", "number", "number", "number"],
                )
                gr.Plot(value=performance_plot(), label="Kết quả Test của trọng số đang sử dụng")
                gr.Markdown(
                    "**Joint Model Share có điểm cao nhất trong 5 baseline mới:** "
                    "ACD Micro F1 **88,46%**, SC Gold Macro F1 **78,98%**, Pair Micro F1 **77,65%**.\n\n"
                    "**Share:** một mạng phân loại cảm xúc nhận biểu diễn riêng của từng khía cạnh, "
                    "dùng chung tham số giữa các khía cạnh. **w/o Share:** mỗi khía cạnh có mạng "
                    "phân loại cảm xúc riêng. Bảng điểm chưa "
                    "chứng minh riêng việc bỏ chia sẻ là nguyên nhân cải thiện."
                )
                for spec in MODELS.values():
                    gr.Markdown(f"**{spec.label}:** {spec.description}")
                with gr.Accordion("Kết quả chẩn đoán checkpoint cũ", open=False):
                    measured, note = measured_results()
                    gr.Markdown(note)
                    gr.Dataframe(
                        headers=[
                            "Model",
                            "Số mẫu",
                            "ACD F1 phẳng (%)",
                            "SC F1 phẳng + vắng mặt (%)",
                            "SC F1 trên khía cạnh thật (%)",
                            "Tình trạng đánh giá",
                        ],
                        value=measured,
                        interactive=False,
                    )
                    gr.Markdown(
                        "**Chỉ áp dụng cho checkpoint cũ, không dùng cho dự đoán hiện tại:** thiếu Dev.csv gốc và hồ sơ huấn luyện "
                        "đầy đủ; LSTM gốc thiếu Conv1D và pooling kép trong sơ đồ slide 24; "
                        "Attention trong code dùng query chung thay vì aspect embedding "
                        "trong phần lý thuyết ATAE. Chi tiết, checksum và pipeline nằm trong docs/MODEL_AUDIT.md."
                    )
            with gr.Tab("Tình trạng mô hình"):
                gr.Markdown(
                    "### Kiểm tra tài nguyên và suy luận\n"
                    "Khi mở app, từng mô hình được thử bằng một đánh giá tiếng Việt thật. "
                    "Chỉ mô hình chạy thành công mới có trong danh sách chọn."
                )
                availability = gr.Dataframe(
                    headers=["Mô hình", "Tình trạng", "Giải thích"],
                    value=[],
                    interactive=False,
                    wrap=True,
                )
                refresh = gr.Button("Kiểm tra lại mô hình")
    return choices, availability, refresh
