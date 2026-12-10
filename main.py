"""Vietnamese aspect-based sentiment analysis, served with Gradio."""

import logging
import os
from dataclasses import asdict
from html import escape
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr

from inference import MAX_CHARACTERS, MODELS, InferenceError, predict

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
            f'<div class="aspect-card"><div class="aspect-top"><strong>{escape(row["label"])}</strong>'
            f'<span class="sentiment {row["sentiment"].lower()}">{escape(row["sentiment_label"])}</span></div>'
            f'<div class="score-label"><span>Điểm phát hiện khía cạnh</span><strong>{row["aspect_score"]:.1%}</strong></div>'
            f'<div class="score-track"><div style="width:{row["aspect_score"] * 100:.2f}%"></div></div></div>'
            for row in sorted(detected, key=lambda row: row["aspect_score"], reverse=True)
        )
    return f'<div class="metrics">{metrics}</div><div class="aspect-grid">{cards}</div>'


def infer_single_comment(comment, model_choice="CAE", threshold=None):
    """UI callback: clear old output on invalid input or resource failure."""
    try:
        result = predict(comment, model_choice, threshold)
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
            row["sentiment_label"],
            round(row["aspect_score"] * 100, 2),
            round(row["sentiment_score"] * 100, 2),
        ]
        for row in result.aspects
        if row["detected"]
    ]
    status = f"**{MODELS[result.model].label}** · {result.elapsed:.2f} giây · {result.token_count} token · ngưỡng {result.threshold:.2f}"
    if result.truncated:
        status += "\n\n⚠️ Đánh giá dài: mô hình chỉ xử lý 128 token đầu tiên. Hãy chia nhỏ để phân tích đầy đủ."
    return render_summary(result), status, rows, asdict(result), comment


def compare_models(comment):
    rows = []
    failures = 0
    for key, spec in MODELS.items():
        try:
            result = predict(comment, key)
            found = [row for row in result.aspects if row["detected"]]
            for row in found:
                rows.append(
                    [
                        spec.label,
                        row["label"],
                        row["sentiment_label"],
                        round(row["aspect_score"] * 100, 2),
                    ]
                )
            if not found:
                rows.append([spec.label, "Chưa phát hiện khía cạnh", "—", None])
        except ValueError as exc:
            return [], str(exc)
        except InferenceError as exc:
            failures += 1
            rows.append([spec.label, str(exc), "—", None])
        except Exception:
            logger.exception("Comparison error for %s", key)
            failures += 1
            rows.append(
                [spec.label, "Không thể chạy mô hình. Kiểm tra nhật ký máy chủ.", "—", None]
            )
    status = "Đã so sánh 4 mô hình với ngưỡng mặc định của từng checkpoint."
    if failures:
        status = f"Đã xử lý {4 - failures}/4 mô hình; xem các lỗi trong bảng."
    return rows, status + " Điểm mô hình chưa được hiệu chuẩn để so sánh độ chính xác."


def model_settings(key):
    spec = MODELS[key]
    return spec.description, gr.Slider(value=spec.threshold)


def build_app():
    with gr.Blocks(title="Lăng kính · Phân tích đánh giá", analytics_enabled=False) as app:
        gr.HTML("""<header class="topbar"><div class="brand"><span class="brand-mark">◈</span> lăng kính<span class="brand-tag">VIETNAMESE ABSA</span></div><span class="topbar-note">Hiểu rõ từng khía cạnh</span></header>
        <section class="hero"><div class="eyebrow">TỪ ĐÁNH GIÁ ĐẾN THẤU HIỂU</div><h1>Lắng nghe điều khách hàng<br><span>thực sự cảm nhận.</span></h1><p>Phân tích cảm xúc trong đánh giá điện thoại tiếng Việt.<br>Nhìn rõ điểm được yêu thích và những điều cần cải thiện.</p><div class="hero-tags"><span>10 khía cạnh sản phẩm</span><span>3 sắc thái cảm xúc</span><span>4 mô hình có sẵn</span></div></section>""")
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
                    value="CAE",
                    label="Mô hình phân tích",
                    allow_custom_value=False,
                )
                description = gr.Markdown(MODELS["CAE"].description, elem_classes="hint")
                with gr.Accordion("Tùy chỉnh ngưỡng phát hiện", open=False):
                    threshold = gr.Slider(
                        minimum=0.05,
                        maximum=0.95,
                        step=0.05,
                        value=0.4,
                        label="Ngưỡng khía cạnh",
                        info="Giảm ngưỡng để phát hiện nhiều khía cạnh hơn; tăng để chọn lọc hơn.",
                    )
                    gr.Markdown("Đổi mô hình sẽ khôi phục ngưỡng mặc định của mô hình đó.")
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
                    with gr.Tab("So sánh mô hình"):
                        gr.Markdown(
                            "Xem cách bốn mô hình phân tích cùng một đánh giá. Mỗi mô hình dùng ngưỡng mặc định riêng."
                        )
                        compare = gr.Button("So sánh 4 mô hình", variant="secondary")
                        comparison_status = gr.Markdown(
                            "Lần đầu có thể lâu hơn do cần tải mô hình.", elem_classes="hint"
                        )
                        comparison = gr.Dataframe(
                            headers=["Mô hình", "Khía cạnh", "Cảm xúc", "Điểm khía cạnh (%)"],
                            datatype=["str", "str", "str", "number"],
                            value=[],
                            interactive=False,
                            wrap=True,
                            type="array",
                            label="Đối chiếu kết quả",
                        )
                gr.Markdown(
                    "**Đọc kết quả:** Điểm là đầu ra của mô hình, chưa được hiệu chuẩn thành độ chính xác. Các mô hình có thể cho kết quả khác nhau; hãy đối chiếu với nội dung đánh giá.",
                    elem_classes="result-note",
                )
        with gr.Accordion("App hiểu những khía cạnh nào?", open=False):
            gr.Markdown(
                "**Camera · Tính năng · Pin · Hiệu năng · Thiết kế · Tổng quan · Giá cả · Màn hình · Dịch vụ & phụ kiện · Bộ nhớ**\n\nMỗi khía cạnh được gán một trong ba cảm xúc: tích cực, trung tính hoặc tiêu cực. App được thiết kế cho đánh giá điện thoại tiếng Việt. Kết quả ngoài lĩnh vực này có thể kém phù hợp."
            )
        gr.HTML(
            '<footer class="app-footer"><span>◈ lăng kính</span><span>Vietnamese Aspect-Based Sentiment Analysis</span></footer>'
        )
        outputs = [summary, status, table, details, original]
        run = analyze.click(
            infer_single_comment,
            [comment, choice, threshold],
            outputs,
            api_name="analyze",
            concurrency_id="inference",
            concurrency_limit=1,
        )
        comparison_run = compare.click(
            compare_models,
            [comment],
            [comparison, comparison_status],
            api_name="compare",
            concurrency_id="inference",
            concurrency_limit=1,
        )
        choice.change(model_settings, [choice], [description, threshold], queue=False)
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
            ),
            outputs=[comment] + outputs + [comparison, comparison_status],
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
