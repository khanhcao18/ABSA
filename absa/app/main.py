"""Vietnamese aspect-based sentiment analysis, served with Gradio."""

import logging
import os
from dataclasses import asdict
from html import escape
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr

from absa.app.analysis_tools import (
    COMPARISON_HEADERS,
    compare_records,
    comparison_rows,
    comparison_status,
    distribution_plot,
    export_records,
    export_single,
    percent,
)
from absa.app.ui_sections import add_sections, refresh_availability
from absa.core.serving import MAX_CHARACTERS, MODELS, InferenceError, canonical_model, predict

logger = logging.getLogger(__name__)
EMPTY_SUMMARY = '<div class="empty-state"><span class="empty-icon">◎</span><h3>Mỗi đánh giá, nhiều góc nhìn</h3><p>Nhập đánh giá hoặc chọn ví dụ bên dưới.<br>Kết quả theo từng khía cạnh sẽ xuất hiện ở đây.</p></div>'
EMPTY_DETAILS = {"trạng_thái": "Chưa phân tích"}
EXAMPLES = [
    ["Camera chụp rất đẹp, màn hình sắc nét nhưng pin tụt nhanh và giá hơi cao."],
    ["Máy chạy mượt, chơi game ổn, thiết kế đẹp và cầm rất vừa tay."],
    ["Pin dùng được cả ngày. Nhân viên tư vấn nhiệt tình nhưng giao hàng hơi chậm."],
    ["Bộ nhớ ít, mở nhiều ứng dụng thì bị lag. Bù lại giá khá hợp lý."],
]


def render_summary(result):
    detected = [row for row in result.aspects if row["detected"]]
    counts = {
        sentiment: sum(row["sentiment"] == sentiment for row in detected)
        for sentiment in ("Positive", "Neutral", "Negative")
    }
    metrics = "".join(
        f'<div class="metric {style}"><strong>{count}</strong><span>{label}</span></div>'
        for count, label, style in [
            (len(detected), "Khía cạnh", "total"),
            (counts["Positive"], "Tích cực", "positive"),
            (counts["Neutral"], "Trung tính", "neutral"),
            (counts["Negative"], "Tiêu cực", "negative"),
        ]
    )
    if not detected:
        cards = '<div class="no-results">Chưa có khía cạnh nào vượt ngưỡng phát hiện. Thử mô tả cụ thể hơn hoặc giảm ngưỡng trong tùy chỉnh.</div>'
    else:
        cards = "".join(
            render_aspect(row)
            for row in sorted(detected, key=lambda row: row["aspect_score"] or 0, reverse=True)
        )
    return f'<div class="metrics">{metrics}</div><div class="aspect-grid">{cards}</div>'


def render_aspect(row):
    style = (row["sentiment"] or "unassigned").lower()
    label = row["sentiment_label"] or "Chưa gán nhãn"
    score = row["aspect_score"]
    bar = (
        f'<div class="score-label"><span>Điểm phát hiện khía cạnh</span><strong>{score:.1%}</strong></div>'
        f'<div class="score-track"><div style="width:{score * 100:.2f}%"></div></div>'
        if score is not None
        else f'<div class="score-label">Biên phân lớp SVM: {row["aspect_margin"]:.4f}</div>'
        if row.get("aspect_margin") is not None
        else '<div class="score-label">SVM không cung cấp xác suất</div>'
    )
    return (
        f'<div class="aspect-card"><div class="aspect-top"><strong>{escape(row["label"])}</strong>'
        f'<span class="sentiment {style}">{escape(label)}</span></div>{bar}</div>'
    )


def infer_single_comment(
    comment, model_choice="Joint Model Share", threshold=None, use_custom_threshold=False
):
    """UI callback: clear old output on invalid input or resource failure."""
    try:
        result = predict(comment, model_choice, threshold if use_custom_threshold else None)
    except (ValueError, InferenceError) as exc:
        logger.info("Analysis unavailable: %s", type(exc).__name__)
        return (
            f'<div class="error-state" role="alert">{escape(str(exc))}</div>',
            "Chưa có kết quả · kiểm tra nội dung hoặc cấu hình mô hình.",
            [],
            {},
            "",
        )
    except Exception:
        logger.exception("Unexpected analysis error")
        return (
            '<div class="error-state" role="alert">Có lỗi khi phân tích. Hãy thử lại hoặc kiểm tra nhật ký máy chủ.</div>',
            "Phân tích chưa hoàn tất.",
            [],
            {},
            "",
        )
    rows = [
        [
            row["label"],
            row["sentiment_label"] or "Chưa gán nhãn",
            percent(row["aspect_score"]),
            percent(row["sentiment_score"]),
        ]
        for row in result.aspects
        if row["detected"]
    ]
    status = f"**{MODELS[canonical_model(result.model)].label}** · {result.elapsed:.2f} giây"
    if result.threshold is not None:
        if result.token_count is not None:
            status += f" · {result.token_count} token"
        status += f" · ngưỡng {result.threshold:.6f}"
        if result.score_method == "signed_svc_decision_margin":
            status += " · SVM dùng biên phân lớp, không cung cấp xác suất"
    else:
        status += (
            " · xác suất ước lượng SVM (Platt scaling); nhãn theo biên phân lớp"
            if result.score_method == "libsvm_platt_cv5"
            else " · quyết định SVM · không cung cấp xác suất"
        )
    if result.warnings:
        status += "\n\n" + "\n\n".join(result.warnings)
    if result.truncated:
        status += "\n\n⚠️ Đánh giá dài: mô hình chỉ xử lý 128 token đầu tiên. Hãy chia nhỏ để phân tích đầy đủ."
    return render_summary(result), status, rows, asdict(result), comment


def compare_models(comment):
    rows, status, _, _ = compare_with_details(comment)
    return rows, status


def compare_with_details(comment):
    try:
        records = compare_records(comment)
        return (
            comparison_rows(records),
            comparison_status(records),
            records,
            distribution_plot(records),
        )
    except ValueError as exc:
        return [], str(exc), [], distribution_plot([])


def model_settings(key):
    spec = MODELS[key]
    return (
        spec.description,
        gr.Slider(value=spec.threshold, interactive=False),
        gr.Checkbox(value=False, interactive=key != "SVM"),
    )


def custom_threshold_settings(enabled, key):
    return gr.Slider(interactive=bool(enabled and key != "SVM"))


def build_app():
    with gr.Blocks(
        title="ABSA Studio · Phân tích đánh giá", analytics_enabled=False, delete_cache=(3600, 3600)
    ) as app:
        gr.HTML("""<header class="topbar">
        <div class="brand">
          <span class="brand-mark" aria-hidden="true">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none" focusable="false">
              <path d="M5 4.5h14a1.5 1.5 0 0 1 1.5 1.5v10a1.5 1.5 0 0 1-1.5 1.5h-8l-5.5 3v-3H5A1.5 1.5 0 0 1 3.5 16V6A1.5 1.5 0 0 1 5 4.5Z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
              <path d="M8 13v-3m4 3V8m4 5V9" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
            </svg>
          </span>
          <div class="brand-copy"><span class="brand-name">ABSA Studio</span><span class="brand-subtitle">Phân tích cảm xúc tiếng Việt</span></div>
        </div>
        <span class="topbar-note">Hiểu rõ từng khía cạnh</span></header>
        <section class="hero">
          <div class="hero-copy">
            <div class="eyebrow">TỪ ĐÁNH GIÁ ĐẾN THẤU HIỂU</div>
            <h1>Lắng nghe điều khách hàng<br><span>thực sự cảm nhận.</span></h1>
            <p>Phân tích cảm xúc trong đánh giá điện thoại tiếng Việt.<br>Nhìn rõ điểm được yêu thích và những điều cần cải thiện.</p>
            <div class="hero-tags"><span>10 khía cạnh sản phẩm</span><span>3 sắc thái cảm xúc</span><span>5 cấu hình mô hình</span></div>
          </div>
          <div class="hero-visual" role="img" aria-label="Minh họa phân tích một đánh giá thành các khía cạnh: Camera tích cực, Pin tiêu cực, Hiệu năng trung tính.">
            <div class="hero-scene" aria-hidden="true">
              <svg class="hero-connections" viewBox="0 0 340 300" fill="none">
                <path d="M160 82v16H55v66M82 192h22v-62h28M82 192h50M104 192v64h28" stroke="currentColor" stroke-width="1.5" stroke-dasharray="4 5" stroke-linecap="round" stroke-linejoin="round"/>
                <circle cx="104" cy="192" r="3" fill="currentColor"/>
              </svg>
              <div class="hero-review"><span class="hero-review-label">MỘT ĐÁNH GIÁ</span><span>“Camera đẹp, pin hơi yếu,<br>hiệu năng bình thường.”</span></div>
              <div class="hero-hub">
                <svg width="27" height="27" viewBox="0 0 24 24" fill="none">
                  <path d="M5 4.5h14a1.5 1.5 0 0 1 1.5 1.5v10a1.5 1.5 0 0 1-1.5 1.5h-8l-5.5 3v-3H5A1.5 1.5 0 0 1 3.5 16V6A1.5 1.5 0 0 1 5 4.5Z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
                  <path d="M8 13v-3m4 3V8m4 5V9" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
                </svg>
              </div>
              <div class="hero-aspect hero-aspect-camera"><span>Camera</span><span class="hero-polarity hero-polarity-positive">Tích cực</span></div>
              <div class="hero-aspect hero-aspect-battery"><span>Pin</span><span class="hero-polarity hero-polarity-negative">Tiêu cực</span></div>
              <div class="hero-aspect hero-aspect-performance"><span>Hiệu năng</span><span class="hero-polarity hero-polarity-neutral">Trung tính</span></div>
            </div>
          </div>
        </section>""")
        with gr.Row(equal_height=False, elem_id="workspace"):
            with gr.Column(scale=5, min_width=300, elem_classes="input-panel"):
                gr.Markdown(
                    "### 01 / Đánh giá của bạn\nMột đánh giá có thể chứa nhiều cảm xúc khác nhau."
                )
                comment = gr.Textbox(
                    label="Nội dung đánh giá",
                    placeholder="Ví dụ: Camera chụp đẹp, máy chạy mượt nhưng pin hơi yếu…",
                    lines=7,
                    max_lines=12,
                    max_length=MAX_CHARACTERS,
                )
                gr.Markdown(
                    "Tối đa 5.000 ký tự. Với đánh giá dài, mô hình xử lý 128 token đầu.",
                    elem_classes="hint",
                )
                choice = gr.Dropdown(
                    choices=[(spec.label, key) for key, spec in MODELS.items()],
                    value="Joint Model Share",
                    label="Mô hình phân tích",
                    allow_custom_value=False,
                    interactive=False,
                )
                description = gr.Markdown(
                    "Đang kiểm tra các mô hình khi mở app…", elem_classes="hint"
                )
                with gr.Accordion("Tùy chỉnh ngưỡng phát hiện", open=False):
                    use_custom_threshold = gr.Checkbox(
                        value=False,
                        label="Dùng ngưỡng tùy chỉnh",
                        info="Mặc định dùng đúng ngưỡng Dev đã chọn khi đánh giá mô hình.",
                    )
                    threshold = gr.Slider(
                        minimum=0.05,
                        maximum=0.95,
                        step=0.05,
                        value=MODELS["Joint Model Share"].threshold,
                        interactive=False,
                        label="Ngưỡng khía cạnh",
                        info="Giảm ngưỡng để phát hiện nhiều khía cạnh hơn; tăng để chọn lọc hơn.",
                    )
                    gr.Markdown(
                        "Đổi mô hình sẽ khôi phục ngưỡng Dev. SVM luôn dùng ngưỡng Dev riêng trên biên phân lớp."
                    )
                with gr.Row():
                    analyze = gr.Button("Phân tích đánh giá →", variant="primary", scale=3)
                    clear = gr.Button("Xóa", variant="secondary", scale=1)
                gr.Examples(
                    EXAMPLES,
                    inputs=[comment],
                    label="Thử một đánh giá mẫu",
                    examples_per_page=4,
                    example_labels=[
                        "Camera đẹp, pin yếu và giá cao",
                        "Hiệu năng tốt và thiết kế đẹp",
                        "Pin bền, giao hàng chậm",
                        "Bộ nhớ ít, giá hợp lý",
                    ],
                )
            with gr.Column(scale=6, min_width=300, elem_classes="result-panel"):
                gr.Markdown("### 02 / Góc nhìn từ dữ liệu")
                with gr.Tabs():
                    with gr.Tab("Kết quả phân tích"):
                        summary = gr.HTML(EMPTY_SUMMARY)
                        status = gr.Markdown("Sẵn sàng phân tích", elem_classes="hint")
                        with gr.Accordion("Bảng kết quả & dữ liệu chi tiết", open=False):
                            table = gr.Dataframe(
                                headers=[
                                    "Khía cạnh",
                                    "Cảm xúc",
                                    "Điểm khía cạnh (%)",
                                    "Điểm cảm xúc (%)",
                                ],
                                datatype=["str", "str", "number", "number"],
                                value=[],
                                interactive=False,
                                wrap=True,
                                type="array",
                                label="Các khía cạnh được phát hiện",
                            )
                            original = gr.Textbox(
                                label="Đánh giá đã phân tích", interactive=False, lines=2
                            )
                            details = gr.JSON(value=EMPTY_DETAILS, label="Dữ liệu mô hình")
                        with gr.Row():
                            single_format = gr.Radio(
                                ["csv", "json"], value="csv", label="Định dạng xuất"
                            )
                            single_export = gr.Button("Xuất kết quả phân tích")
                        single_download = gr.File(label="Tải kết quả phân tích", interactive=False)
                    with gr.Tab("So sánh mô hình"):
                        gr.Markdown(
                            "So sánh năm baseline với trọng số mới và ngưỡng Dev riêng của từng mô hình; mô hình chưa khả dụng sẽ có giải thích."
                        )
                        compare = gr.Button("So sánh các mô hình", variant="secondary")
                        comparison_status = gr.Markdown(
                            "Lần đầu có thể lâu hơn do cần tải mô hình.", elem_classes="hint"
                        )
                        comparison = gr.Dataframe(
                            headers=COMPARISON_HEADERS,
                            datatype=["str", "str", "str", "number", "number", "number"],
                            value=[],
                            interactive=False,
                            wrap=True,
                            type="array",
                            label="Đối chiếu kết quả",
                        )
                        compare_state = gr.State([])
                        compare_chart = gr.Plot(label="Phân bố cảm xúc khi so sánh")
                        with gr.Row():
                            compare_format = gr.Radio(
                                ["csv", "json"], value="csv", label="Định dạng xuất"
                            )
                            compare_export = gr.Button("Xuất kết quả so sánh")
                        compare_download = gr.File(label="Tải kết quả so sánh", interactive=False)
                gr.Markdown(
                    "**Đọc kết quả:** SVM dùng biên phân lớp, không cung cấp xác suất. Neural hiển thị điểm sigmoid/softmax. Điểm không bảo đảm dự đoán đúng cho từng câu; hãy đối chiếu với nội dung đánh giá.",
                    elem_classes="result-note",
                )
        with gr.Accordion("App hiểu những khía cạnh nào?", open=False):
            gr.Markdown(
                "**Camera · Tính năng · Pin · Hiệu năng · Thiết kế · Tổng quan · Giá cả · Màn hình · Dịch vụ & phụ kiện · Bộ nhớ**\n\nMỗi khía cạnh được gán một trong ba cảm xúc: tích cực, trung tính hoặc tiêu cực. App được thiết kế cho đánh giá điện thoại tiếng Việt. Kết quả ngoài lĩnh vực này có thể kém phù hợp."
            )
        batch_choices, availability, refresh = add_sections()
        gr.HTML(
            '<footer class="app-footer"><span>ABSA Studio</span><span>Vietnamese Aspect-Based Sentiment Analysis</span></footer>'
        )
        outputs = [summary, status, table, details, original]
        run = analyze.click(
            infer_single_comment,
            [comment, choice, threshold, use_custom_threshold],
            outputs,
            api_name="analyze",
            concurrency_id="inference",
            concurrency_limit=1,
        )
        comparison_run = compare.click(
            compare_with_details,
            [comment],
            [comparison, comparison_status, compare_state, compare_chart],
            api_name="compare",
            concurrency_id="inference",
            concurrency_limit=1,
        )
        run.then(lambda: None, outputs=single_download, queue=False)
        comparison_run.then(lambda: None, outputs=compare_download, queue=False)
        single_export.click(
            export_single,
            [details, original, single_format],
            single_download,
            api_name="export_single",
        )
        compare_export.click(
            export_records,
            [compare_state, compare_format],
            compare_download,
            api_name="export_comparison",
        )
        availability_outputs = [
            choice,
            batch_choices,
            availability,
            description,
            threshold,
            use_custom_threshold,
        ]
        app.load(
            refresh_availability,
            [choice],
            availability_outputs,
            concurrency_id="inference",
            concurrency_limit=1,
            api_name="model_status",
        )
        refresh.click(
            refresh_availability,
            [choice],
            availability_outputs,
            concurrency_id="inference",
            concurrency_limit=1,
            api_name="refresh_models",
        )
        choice.change(
            model_settings, [choice], [description, threshold, use_custom_threshold], queue=False
        )
        use_custom_threshold.change(
            custom_threshold_settings, [use_custom_threshold, choice], threshold, queue=False
        )
        clear.click(
            lambda: (
                "",
                EMPTY_SUMMARY,
                "Sẵn sàng phân tích",
                [],
                EMPTY_DETAILS,
                "",
                [],
                "Sẵn sàng so sánh",
                [],
                None,
                None,
                None,
            ),
            outputs=[comment]
            + outputs
            + [
                comparison,
                comparison_status,
                compare_state,
                compare_chart,
                single_download,
                compare_download,
            ],
            cancels=[run, comparison_run],
            queue=False,
        )
    return app.queue(max_size=20, default_concurrency_limit=1, api_open=False)


def launch_app():
    logging.basicConfig(level=logging.INFO)
    return build_app().launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        share=os.environ.get("GRADIO_SHARE", "false").lower() == "true",
        theme=gr.themes.Soft(
            primary_hue="emerald",
            secondary_hue="teal",
            neutral_hue="slate",
            font=["system-ui", "sans-serif"],
        ),
        css=Path(__file__).with_name("styles.css").read_text(),
        footer_links=[],
    )


if __name__ == "__main__":
    launch_app()
