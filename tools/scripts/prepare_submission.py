"""Create a local handover snapshot without modifying existing deliverables."""

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOLDERS = (
    "01_Report",
    "02_Installation_Guide",
    "03_Presentation",
    "04_Demo_Videos",
    "05_Installation_Video",
    "06_Source_Code_Data",
    "07_Experiments",
    "08_References",
)
WEIGHTS = {".pt", ".pth", ".bin", ".safetensors", ".onnx"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "submission/ABSA_Handover")
    parser.add_argument(
        "--include-training-checkpoints",
        action="store_true",
        help="Also copy experiment model states, including large smoke checkpoints (many GB).",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    # A new destination protects previous snapshots and hand-edited submission files.
    if output == ROOT or ROOT.is_relative_to(output):
        parser.error("Output must not be the project root or an ancestor of it")
    for name in ("absa", "data", "docs", "tools", "experiments"):
        if output.is_relative_to(ROOT / name):
            parser.error("Use a destination outside the source directories")
    if output.exists():
        parser.error("Output already exists; choose a new --output to preserve that snapshot")
    output.mkdir(parents=True)
    for folder in FOLDERS:
        (output / folder).mkdir()
    copied = []
    omitted = []

    def copy(source, destination):
        target = output / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append({
            "source": source.relative_to(ROOT).as_posix(),
            "destination": destination.as_posix(),
            "bytes": source.stat().st_size,
            "sha256": sha256(target),
        })

    def write(name, content):
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content.strip() + "\n", encoding="utf-8")

    project = Path("06_Source_Code_Data/ABSA")
    roots = [ROOT / name for name in ("absa", "data", "docs", "tools", "experiments")]
    for source_root in roots:
        for source in sorted(source_root.rglob("*")):
            relative = source.relative_to(ROOT)
            if not source.is_file() or source.is_symlink():
                continue
            if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
                continue
            if source.suffix in {".pyc", ".pyo"}:
                continue
            if source_root.name == "experiments":
                cached = "cache" in relative.parts
                official_csv = "official_dataset_reference" in relative.parts and source.suffix == ".csv"
                weight = source.suffix in WEIGHTS or source.name in {"ML_Model", "vectorizer_for_ML"}
                reason = None
                if cached and not official_csv:
                    reason = "download/preprocessing cache; rebuild if needed"
                elif weight and not args.include_training_checkpoints:
                    reason = "training checkpoint; opt in with --include-training-checkpoints"
                if reason:
                    omitted.append({
                        "source": relative.as_posix(),
                        "bytes": source.stat().st_size,
                        "reason": reason,
                    })
                    continue
            copy(source, project / relative)
    for name in ("main.py", "README.md", "pyproject.toml", "requirements.txt", ".gitignore"):
        copy(ROOT / name, project / name)

    report_source = ROOT / "docs/output/latex/ABSA_report_source"
    verification = json.loads((report_source / "verification.json").read_text())
    report_pdf = ROOT / "docs/output/pdf/ABSA_report_expanded.pdf"
    if sha256(report_pdf) != verification["sha256"]:
        raise ValueError("Report PDF no longer matches the bundled verification record")
    copy(report_pdf, Path("01_Report/ABSA_report.pdf"))
    for source in sorted(report_source.rglob("*")):
        if source.is_file() and not any(p.startswith(".") or p == "__pycache__" for p in source.relative_to(report_source).parts):
            copy(source, Path("01_Report/LaTeX_Source") / source.relative_to(report_source))
    for name in ("ABSA_report_revised.pdf", "ABSA_report_revised_v2.pdf"):
        copy(ROOT / "docs/output/pdf" / name, Path("01_Report/Other_Versions") / name)

    # Keep original names and protocols: different runs must not become one benchmark.
    for relative in (
        "experiments/exp01_main/tables",
        "experiments/exp01b_sota/tables",
        "experiments/exp02_aspect_complexity/results/svm_train_only_01",
        "experiments/exp02_aspect_complexity/results/overall_macro_f1_svm_corrected",
    ):
        for source in sorted((ROOT / relative).rglob("*")):
            if source.is_file() and source.suffix in {".csv", ".json", ".md", ".tex", ".png", ".svg"}:
                copy(source, Path("07_Experiments") / source.relative_to(ROOT))

    write("README.txt", """
ABSA — BỘ BÀN GIAO TRONG MÁY

Đây là bản chuẩn bị, chưa phải bộ nộp cuối đã được duyệt.
Mở CHECKLIST.md để xem việc còn thiếu; mở TASKS.csv bằng Excel/Google Sheets
để điền người phụ trách và hạn hoàn thành.

01_Report: PDF và LaTeX có sẵn; các PDF khác nằm trong Other_Versions.
02_Installation_Guide: hướng dẫn cài đặt và chạy dự án.
03_Presentation: dàn ý slide, CHƯA có PPT/PPTX.
04_Demo_Videos: kịch bản từng use case, CHƯA có video.
05_Installation_Video: kịch bản quay cài đặt, CHƯA có video.
06_Source_Code_Data/ABSA: bản sao mã nguồn, dữ liệu và trọng số ứng dụng.
07_Experiments: một số bảng/biểu đồ và chỉ mục các kết quả thực nghiệm.
08_References: danh mục trích từ báo cáo; CHƯA tập hợp PDF bài báo.

CÁCH CHẠY NHANH (macOS/Linux, Python 3.11)
cd 06_Source_Code_Data/ABSA
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m absa app
Mở http://127.0.0.1:7860; dừng bằng Ctrl+C.
Internet có thể cần cho lần đầu nạp tokenizer. Xem hướng dẫn chi tiết ở mục 02.

CẤU HÌNH VÀ TRIỂN KHAI
GRADIO_SERVER_NAME mặc định 127.0.0.1, GRADIO_SERVER_PORT mặc định 7860.
Để chạy trên máy chủ nội bộ: đặt GRADIO_SERVER_NAME=0.0.0.0 rồi chạy lệnh app.
Các thư viện cơ bản: Gradio, PyTorch, Transformers, PyVi, NumPy, Pandas,
scikit-learn và Plotly; phiên bản/ràng buộc nằm trong tools/requirements/base.txt.
Huấn luyện thêm: pip install -r tools/requirements/training.txt.
Transformer: pip install -r tools/requirements/transformers.txt.

PHẠM VI BẢN SAO
Nguồn lấy từ cây làm việc hiện tại, gồm cả sửa đổi chưa commit.
Không sao chép .git, môi trường .venv hoặc thư mục ẩn/cache.
Trọng số ứng dụng trong data/artifacts/ được giữ nguyên.
Checkpoint các lần huấn luyện trong experiments/ mặc định được bỏ qua.
Danh sách cụ thể: 07_Experiments/OMITTED_FILES.csv.
Các checkpoint đó có thể cần để chạy lại đánh giá neural/Transformer.
Không suy ra rằng mọi thực nghiệm chạy được chỉ từ bản đóng gói mặc định.

ĐỂ TẠO BẢN MỚI
Chạy từ repository gốc, chọn thư mục chưa tồn tại:
python3 tools/scripts/prepare_submission.py --output submission/ABSA_Handover_v2
Muốn kèm checkpoint huấn luyện (nhiều GB), thêm --include-training-checkpoints.
Script không ghi đè bộ đã tạo và không chạy huấn luyện.

TRƯỚC KHI NỘP
Chốt PDF/source khớp nhau và template chính thức; bổ sung PPTX, video,
PDF tài liệu tham khảo và checkpoint cần cho các chức năng trình diễn.
Upload thư mục này lên Google Drive, chia sẻ haipv.expert@gmail.com,
kiểm tra toàn bộ quyền truy cập và cập nhật link vào bảng tổng hợp.
Hiện chưa có thao tác upload, chia sẻ Drive hoặc sửa bảng tổng hợp.
""")
    write("CHECKLIST.md", """
# Checklist bàn giao ABSA

## Đã chuẩn bị trong bản này
- [x] Tạo 8 thư mục theo danh mục yêu cầu.
- [x] Sao chép PDF báo cáo và mã nguồn LaTeX cùng assets.
- [x] Giữ các PDF khác trong Other_Versions để nhóm lựa chọn.
- [x] Tạo README.txt, hướng dẫn cài đặt, cấu hình và chạy.
- [x] Sao chép source, Train/Test, derived splits, trọng số ứng dụng và kết quả lưu sẵn.
- [x] Tạo dàn ý slide, kịch bản demo riêng và kịch bản cài đặt.
- [x] Trích danh mục tài liệu tham khảo từ báo cáo hiện có.

## Cần hoàn thiện trước khi nộp
- [ ] Xác nhận hạn nộp và nhận template chính thức từ giảng viên.
- [ ] Chọn bản báo cáo cuối; đối chiếu PDF, LaTeX, template và nguồn số liệu.
- [ ] Chốt một protocol kết quả cho báo cáo/slide; không ghép số liệu khác lần chạy.
- [ ] Biên dịch lại LaTeX của bản cuối và kiểm tra PDF.
- [ ] Tạo hoặc bổ sung slide PPT/PPTX đã dùng khi trình bày.
- [ ] Quay từng video trong 04_Demo_Videos; đối chiếu số use case thực tế.
- [ ] Quay video cài đặt trong môi trường mới.
- [ ] Bổ sung PDF bài báo vào 08_References/Papers và cập nhật danh mục.
- [ ] Bổ sung checkpoint cần dùng từ OMITTED_FILES.csv nếu trình diễn/đánh giá cần chúng.
- [ ] Chạy thử từ bản sao bằng hướng dẫn, kiểm tra các mô hình sẽ trình diễn.
- [ ] Điền người phụ trách, hạn hoàn thành trong TASKS.csv.
- [ ] Upload lên Drive và chia sẻ haipv.expert@gmail.com.
- [ ] Kiểm tra tài khoản giảng viên truy cập được mọi thư mục/tệp.
- [ ] Điền link vào đúng dòng nhóm ở bảng tổng hợp và gửi link cho giảng viên.

## Sau bảo vệ — vòng đánh giá thứ hai
- [ ] Ghi lại góp ý và người xử lý trong SECOND_ROUND.md.
- [ ] Cập nhật source code và datasets.
- [ ] Quay lại demo thể hiện chức năng đã hoàn thiện.
- [ ] Sửa báo cáo tiếng Việt hoặc tiếng Anh theo template LaTeX/Word được quy định.
- [ ] Cập nhật Drive; giữ lịch sử phiên bản để phân biệt trước/sau sửa.

Các dấu đã chuẩn bị chỉ xác nhận tệp đã được tạo/sao chép; không chứng nhận
báo cáo đúng template hoặc môi trường mới đã được kiểm thử.
""")
    write("SECOND_ROUND.md", """
# Theo dõi góp ý sau bảo vệ

| STT | Góp ý | Việc sửa | Người phụ trách | Hạn | Trạng thái | Tệp/minh chứng |
|---|---|---|---|---|---|---|
| 1 | Chờ góp ý | | | | Chưa bắt đầu | |

Sau mỗi lần sửa, ghi phiên bản code/dữ liệu, cập nhật PDF và source báo cáo,
quay lại các demo liên quan rồi kiểm tra quyền truy cập trên Drive.
""")
    write("02_Installation_Guide/INSTALLATION.md", r"""
# Cài đặt, cấu hình và chạy ABSA

## Vị trí và môi trường
Chạy lệnh từ `06_Source_Code_Data/ABSA`, không chạy từ thư mục bàn giao gốc.
Python 3.11 là lựa chọn theo README của dự án. Cần trình duyệt và Internet
để tải thư viện/tokenizer chưa có. CPU chạy được ứng dụng; CUDA/MPS là tùy chọn.
Không có yêu cầu máy chủ cơ sở dữ liệu trong cấu hình ứng dụng hiện tại.

## macOS/Linux
```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m absa --help
.venv/bin/python -m absa app
```

## Windows PowerShell
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m absa --help
.\.venv\Scripts\python.exe -m absa app
```
Các lệnh Windows là hướng dẫn tương đương, chưa được chạy kiểm chứng trên Windows.

## Mở và sử dụng
Mở http://127.0.0.1:7860. Chờ danh sách mô hình khả dụng tải xong.
Nhập câu, chọn mô hình khả dụng, bấm Phân tích. Thử tab So sánh mô hình
và chức năng xuất kết quả. Dừng server bằng Ctrl+C.

Ví dụ: “Camera chụp đẹp nhưng pin yếu.” Kết quả phụ thuộc mô hình/ngưỡng;
đây là tình huống minh họa, không phải kết quả dự đoán được đảm bảo.

## Cấu hình và triển khai nội bộ
Ứng dụng đọc GRADIO_SERVER_NAME (mặc định 127.0.0.1), GRADIO_SERVER_PORT
(7860) và GRADIO_SHARE (false). Ví dụ macOS/Linux:
```bash
GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860 .venv/bin/python -m absa app
```
Windows: đặt `$env:GRADIO_SERVER_NAME="0.0.0.0"` trước lệnh chạy app.
Giữ nguyên cấu trúc data/artifacts và tools/archive khi chuyển máy.

## Thư viện
`requirements.txt` trỏ đến `tools/requirements/base.txt`:
Gradio ==6.17.3; Torch >=2.6,<3; Transformers >=4.56,<5;
PyVi >=0.1.1,<0.2; NumPy >=1.26,<3; Pandas >=2.2,<3;
scikit-learn ==1.6.0; Plotly >=5.24,<7.
Ràng buộc gốc trong bản source là nơi tra cứu nếu nhóm cập nhật phiên bản.

Huấn luyện: `python -m pip install -r tools/requirements/training.txt`.
Transformer: `python -m pip install -r tools/requirements/transformers.txt`.
VnCoreNLP cho PhoBERT cần Java 8+ và tài nguyên segmenter; xem
`docs/TRAINING.md`, `tools/scripts/train_transformers_local.sh`.
Một số tài liệu thực nghiệm cũ vẫn dùng đường dẫn trước khi tổ chức lại;
đối chiếu `docs/LAYOUT.md` và `python -m absa --help`.

## Huấn luyện và đánh giá
Xem kịch bản `04_Demo_Videos/04_Training/SCENARIO.md` và docs/TRAINING.md.
Chỉ chạy smoke để minh họa khi quay demo ngắn. Không coi smoke là kết quả benchmark.
Các checkpoint huấn luyện trong experiments mặc định chưa được kèm;
xem `07_Experiments/OMITTED_FILES.csv` trước khi chạy lại đánh giá.

## Xử lý lỗi thường gặp
- Thiếu thư viện: kiểm tra đang dùng Python của .venv; cài đúng nhóm requirements.
- Thiếu tokenizer: kiểm tra Internet và thông báo tải mô hình lần đầu.
- Thiếu checkpoint: kiểm tra data/artifacts; các checkpoint thực nghiệm phải bổ sung riêng.
- Cổng bận: đổi GRADIO_SERVER_PORT sang 7861 rồi mở URL tương ứng.
- Đường dẫn dữ liệu sai: chạy lệnh từ ABSA và giữ cấu trúc thư mục nguyên vẹn.

## Kiểm tra bàn giao
Nhờ thành viên khác tạo môi trường mới và làm lại các bước trên. Ghi hệ điều hành,
phiên bản Python, các mô hình tải được, kết quả thử và lỗi gặp phải vào VALIDATION.md.
""")
    write("02_Installation_Guide/VALIDATION.md", """
# Biên bản kiểm tra môi trường mới

Chưa thực hiện cài đặt trên máy mới trong quá trình tạo bộ bàn giao.

| Ngày | Người kiểm tra | OS/Python | Mô hình đã thử | Kết quả | Lỗi/cách xử lý |
|---|---|---|---|---|---|
| | | | | Chờ kiểm tra | |
""")
    write("01_Report/README.md", """
# Báo cáo

`ABSA_report.pdf` được sao chép từ `docs/output/pdf/ABSA_report_expanded.pdf`.
SHA-256 khớp trường sha256 trong `LaTeX_Source/verification.json`.
`LaTeX_Source/` chứa bản source và assets hiện có đi kèm hồ sơ xác minh đó.
Hai PDF có tên revised được giữ nguyên trong Other_Versions để nhóm so sánh.
Tên “revised_v2” không được tự động xem là bản tương ứng với source này.

Đây là tài liệu dự án hiện có; chưa có template chính thức để xác nhận đúng mẫu.
Nhóm cần chọn một bản cuối và kiểm tra nội dung, số liệu, thông tin nhóm.
Nếu chọn PDF khác, phải bổ sung source tương ứng hoặc biên dịch lại source cuối.

Biên dịch từ thư mục LaTeX_Source (cần cài TeX Live/MiKTeX hoặc dùng Overleaf):
```bash
pdflatex -interaction=nonstopmode -halt-on-error ABSA_report.tex
pdflatex -interaction=nonstopmode -halt-on-error ABSA_report.tex
```
Chưa biên dịch lại trong lần đóng gói này. Không có bài báo công bố riêng được
xác nhận; chỉ bổ sung nếu nhóm có bài báo nghiên cứu riêng.
""")
    write("03_Presentation/SLIDE_OUTLINE.md", """
# Dàn ý trình bày — cần chuyển thành PPT/PPTX

Đây là dàn ý biên soạn, chưa phải slide đã dùng khi bảo vệ.

| Slide | Nội dung | Minh chứng nên dùng |
|---|---|---|
| 1 | Tên đề tài ABSA tiếng Việt, thành viên, lớp, giảng viên | Trang đầu báo cáo; xác nhận thông tin |
| 2 | Bài toán: một câu có nhiều khía cạnh và cảm xúc | Camera đẹp nhưng pin yếu |
| 3 | Đầu vào, đầu ra; ACD, SC và cặp aspect–polarity | 10 khía cạnh, 3 sắc thái |
| 4 | Dữ liệu UIT-ViSFD, nhãn và cách chia dữ liệu | CSV, provenance, manifest splits |
| 5 | Pipeline tiền xử lý → mô hình → quyết định → giao diện | docs/CODE_STRUCTURE.md |
| 6 | SVM, LSTM, Attention và hai Joint Model | Source absa/models |
| 7 | PhoBERT/BamiBERT trong phần thực nghiệm | Ghi rõ khác với các lựa chọn của app |
| 8 | Protocol đánh giá và định nghĩa metric | Protocol đúng lần chạy được chọn |
| 9 | Kết quả tổng thể | Bảng nguồn cùng phiên bản báo cáo cuối |
| 10 | Case study: một/nhiều khía cạnh, cùng/trái cảm xúc | Experiment 2 và ví dụ thực tế |
| 11 | Demo giao diện, so sánh và xuất kết quả | Các video 01–03 |
| 12 | Hạn chế, kết luận và hướng phát triển | Nội dung đã được nhóm xác nhận |

Ghi đường dẫn nguồn số liệu dưới bảng/biểu đồ. Không chuyển số liệu từ nhiều
protocol thành một bảng chung. Bổ sung PPT/PPTX cuối vào thư mục này.
""")
    scenarios = {
        "01_Single_Review": (
            "Phân tích một đánh giá", "01_single_review.mp4",
            "1. Khởi động ứng dụng và giới thiệu đầu vào/đầu ra.\n"
            "2. Nhập ‘Camera chụp đẹp nhưng pin yếu.’\n"
            "3. Chọn mô hình khả dụng, ghi tên/ngưỡng, bấm Phân tích.\n"
            "4. Giải thích bảng khía cạnh/cảm xúc theo kết quả thực tế.\n"
            "5. Thử một câu đơn khía cạnh và nêu khác biệt; không sửa kết quả để khớp lời thoại."
        ),
        "02_Model_Comparison": (
            "So sánh mô hình", "02_model_comparison.mp4",
            "1. Dùng một câu cố định và mở tab So sánh mô hình.\n"
            "2. Bấm so sánh, chờ xử lý và chỉ rõ mô hình nào tải được/thất bại.\n"
            "3. Giải thích điểm khác nhau ở khía cạnh, cảm xúc và thời gian hiển thị.\n"
            "4. Nêu đây là ví dụ tương tác; một câu không thay thế benchmark toàn tập."
        ),
        "03_Result_Export": (
            "Xuất kết quả phân tích", "03_result_export.mp4",
            "1. Phân tích một câu hoặc chạy so sánh trước.\n"
            "2. Chọn định dạng xuất có trên giao diện và bấm Xuất kết quả.\n"
            "3. Tải/mở tệp, đối chiếu nội dung với kết quả trên màn hình.\n"
            "4. Quay rõ tên tệp, các trường và ví dụ cách sử dụng."
        ),
        "04_Training": (
            "Huấn luyện minh họa", "04_training_smoke.mp4",
            "1. Cài nhóm training; chạy từ 06_Source_Code_Data/ABSA.\n"
            "2. Giới thiệu dữ liệu Train và Dev dẫn xuất, seed và lựa chọn embedding.\n"
            "3. Dùng các lệnh dưới đây với thư mục đầu ra CHƯA tồn tại.\n"
            "4. Quay loss/log và tệp sinh ra. Nêu rõ smoke + random embeddings, không phải tái lập FastText.\n\n"
            "```bash\n"
            ".venv/bin/python -m pip install -r tools/requirements/training.txt\n"
            ".venv/bin/python -m absa.cli.prepare_experiment_data --train data/datasets/UIT-ViSFD/Train.csv --output experiments/demo_recording/split --smoke --seed 42\n"
            ".venv/bin/python -m absa train-neural --model 'LSTM Raw' --train experiments/demo_recording/split/train.csv --dev experiments/demo_recording/split/dev.csv --output experiments/demo_recording/lstm --random-embeddings --embedding-dim 16 --epochs 1 --batch-size 8 --device cpu --seed 42 --smoke\n"
            "```\nKhông tự chạy full training để quay video ngắn."
        ),
        "05_Aspect_Complexity": (
            "Case study độ phức tạp khía cạnh", "05_aspect_complexity.mp4",
            "1. Mở báo cáo và kết quả Experiment 2 cùng protocol của nó.\n"
            "2. Giới thiệu nhóm một khía cạnh, nhiều khía cạnh cùng cảm xúc, nhiều khía cạnh trái cảm xúc.\n"
            "3. Minh họa từng nhóm bằng câu nhập trên app; chỉ rõ ví dụ và kết quả đo toàn tập khác nhau.\n"
            "4. Mở group_metrics.csv/biểu đồ của đúng phiên bản báo cáo đã chọn.\n"
            "5. Nêu hạn chế và lỗi thực tế, không suy diễn nguyên nhân chưa được kiểm chứng."
        ),
    }
    for folder, (title, filename, steps) in scenarios.items():
        write(f"04_Demo_Videos/{folder}/SCENARIO.md", f"""
# {title}

Trạng thái: chưa quay. Tên video đề xuất: `{filename}`.
Thời lượng gợi ý 2–4 phút, riêng training có thể 3–5 phút; đây không phải yêu cầu của giảng viên.

{steps}

Video cần đọc được chữ, có lời giải thích và thể hiện kết quả thật.
Ghi phiên bản code, mô hình, dữ liệu và ngày quay trong phần mô tả video.
""")
    write("04_Demo_Videos/README.md", """
# Video demo theo use case

Mỗi thư mục có một kịch bản; đặt video thật vào đúng thư mục sau khi quay.
Danh sách 5 use case là đề xuất dựa trên source hiện có.
Chưa thấy giao diện gán nhãn tích hợp; nếu nhóm có công cụ annotation riêng,
hãy bổ sung một use case/video riêng. Không cần dựng chức năng chỉ vì đề bài lấy ví dụ.
""")
    write("05_Installation_Video/SCENARIO.md", """
# Video cài đặt và cấu hình

Trạng thái: chưa quay. Tên đề xuất: `installation_and_setup.mp4`.

1. Giới thiệu hệ điều hành và kiểm tra Python 3.11.
2. Mở bản source bàn giao, chỉ vị trí requirements và data/artifacts.
3. Tạo môi trường .venv mới trong bản sao dùng để quay.
4. Cài `requirements.txt`; có thể tua nhanh thời gian chờ, giữ thông báo hoàn tất/lỗi thực tế.
5. Chạy `python -m absa --help` bằng Python của .venv.
6. Chạy app, mở http://127.0.0.1:7860 và đợi các mô hình sẵn sàng.
7. Phân tích một câu để chứng minh cài đặt chạy được.
8. Chỉ vị trí hướng dẫn training/Transformer và cách dừng ứng dụng.

Theo INSTALLATION.md ở thư mục 02. Video phải thể hiện cài đặt thật;
không ghi đè môi trường làm việc đang dùng chỉ để quay.
""")
    write("06_Source_Code_Data/README.txt", """
SOURCE CODE VÀ DỮ LIỆU

Mở ABSA/README.txt và ABSA/README.md. Mọi lệnh chạy từ thư mục ABSA.
Source lấy từ cây làm việc hiện tại, bao gồm sửa đổi chưa commit.
Train/Test nằm ở ABSA/data/datasets/UIT-ViSFD.
Trọng số dùng cho ứng dụng nằm ở ABSA/data/artifacts.
Split dẫn xuất nằm ở ABSA/experiments/splits.
Dev chính thức được lưu tham khảo (nếu có trong source) tại
ABSA/experiments/exp01b_sota/cache/official_dataset_reference;
không tự thay Dev dẫn xuất bằng Dev tham khảo trong thực nghiệm đã đóng băng.
Không thấy tệp cơ sở dữ liệu hoặc dịch vụ database riêng trong ứng dụng hiện tại.
Các checkpoint huấn luyện được bỏ qua theo danh sách ở thư mục 07, trừ khi
đã tạo bản này với --include-training-checkpoints.
""")
    # The required README.txt is also next to the runnable source.
    write("06_Source_Code_Data/ABSA/README.txt", """
ABSA — HƯỚNG DẪN SOURCE CODE VÀ DỮ LIỆU

Chạy lệnh từ thư mục có tệp README.txt này. Dùng Python 3.11.

CÀI ĐẶT VÀ THỰC THI (macOS/Linux)
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m absa --help
.venv/bin/python -m absa app
Mở http://127.0.0.1:7860; dừng bằng Ctrl+C.
Lần đầu nạp tokenizer có thể cần Internet.
Windows: dùng py -3.11 để tạo venv và Python tại .venv/Scripts/python.exe.

CẤU HÌNH VÀ TRIỂN KHAI
GRADIO_SERVER_NAME mặc định 127.0.0.1; GRADIO_SERVER_PORT mặc định 7860.
Ví dụ macOS/Linux để chạy trên máy chủ nội bộ:
GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860 .venv/bin/python -m absa app

PHẦN MỀM VÀ THƯ VIỆN
Python 3.11, pip, trình duyệt. Phiên bản thư viện trong tools/requirements/base.txt.
Gradio, Torch, Transformers, PyVi, NumPy, Pandas, scikit-learn và Plotly.
Huấn luyện: .venv/bin/python -m pip install -r tools/requirements/training.txt
Transformer: .venv/bin/python -m pip install -r tools/requirements/transformers.txt
PhoBERT/VnCoreNLP còn cần Java và segmenter; xem docs/TRAINING.md.

DỮ LIỆU VÀ MÔ HÌNH
data/datasets/UIT-ViSFD: Train/Test cùng provenance.
data/artifacts: trọng số ứng dụng đã được kèm.
experiments/splits: Train/Dev dẫn xuất đã có.
Checkpoint huấn luyện trong experiments mặc định không kèm; xem
../../07_Experiments/OMITTED_FILES.csv. Phải bổ sung checkpoint cần thiết
trước khi chạy lại các đánh giá yêu cầu chúng.
Không thấy database riêng trong cấu hình ứng dụng.

THÔNG TIN CHI TIẾT
README.md: bản đồ source và các lệnh chính.
docs/TRAINING.md: huấn luyện/đánh giá; docs/LAYOUT.md: chuyển đường dẫn cũ.
../../02_Installation_Guide/INSTALLATION.md: hướng dẫn bàn giao đầy đủ.
../../CHECKLIST.md: các mục chưa hoàn tất của bộ bàn giao.
""")
    write("07_Experiments/README.md", """
# Kết quả thực nghiệm và phạm vi sao chép

Các bảng/biểu đồ được sao chép nguyên trạng, không tái chạy hay sửa số liệu.
Thư mục experiments tại đây chứa một số kết quả dễ xem; bản cây thực nghiệm
đầy đủ hơn (trừ tệp bị loại) nằm ở `../06_Source_Code_Data/ABSA/experiments`.

- exp01_main: bảng, dự đoán, metric, cấu hình của Experiment 1.
- exp01b_sota: bảng/metric/protocol/log fine-tuning Transformer và các trạng thái pending.
- exp02_aspect_complexity: phân nhóm độ phức tạp; một số bản so sánh SVM Train-only riêng.
- evaluations, audits, smoke_*: chẩn đoán và smoke; không coi là benchmark cuối.
- splits/derived_seed42: split dẫn xuất và manifest có sẵn.

Nhiều bảng thuộc các thời điểm và mô hình khác nhau. Ví dụ một bảng có hàng
pending không phải nguồn để xác nhận kết quả Transformer đã hoàn thành.
Nhóm phải đối chiếu protocol, model/checkpoint và sample IDs với báo cáo cuối.

`OMITTED_FILES.csv` liệt kê từng checkpoint/cache chưa được đưa vào snapshot,
kèm kích thước và lý do. Bản mặc định giữ trọng số ứng dụng trong data nhưng
chưa đủ để bảo đảm chạy lại mọi đánh giá Transformer hoặc training run.
Tạo bản mới với `--include-training-checkpoints` nếu cần checkpoint thực nghiệm.
Cache tải về vẫn không được kèm; tải/setup lại theo hướng dẫn tương ứng.
""")
    bibliography = re.search(
        r"\\begin\{thebibliography\}.*?\n(.*?)\\end\{thebibliography\}",
        (report_source / "ABSA_report.tex").read_text(), re.S,
    ).group(1)
    entries = re.findall(r"\\bibitem\{([^}]+)\}\s*(.*?)(?=\\bibitem|\Z)", bibliography, re.S)
    (output / "08_References/Papers").mkdir()
    write("08_References/REFERENCES_FROM_REPORT.tex", bibliography)
    write("08_References/README.md", """
# Tài liệu tham khảo

Danh mục được trích nguyên văn từ source báo cáo hiện có; chưa tra cứu lại
thông tin xuất bản hoặc tải PDF trong quá trình tạo bộ bàn giao.
REFERENCES.csv dùng để theo dõi việc bổ sung PDF; REFERENCES_FROM_REPORT.tex
giữ nội dung trích dẫn gốc. Các đường dẫn (nếu có) là từ báo cáo, chưa xác minh lại.

Đặt PDF bài báo/tài liệu học thuật vào Papers, đặt tên ví dụ `phan2021_SA2SL.pdf`,
rồi điền đường dẫn và trạng thái trong CSV. Mục ourrepo là mã nguồn dự án,
không cần PDF bài báo. Khi bổ sung hoặc sửa tài liệu, cập nhật cả báo cáo cuối.
""")
    with (output / "08_References/REFERENCES.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["citation_key", "reference_latex", "url_from_report", "pdf_file", "status"])
        for key, content in entries:
            urls = re.findall(r"\\url\{([^}]+)\}", content)
            writer.writerow([key, " ".join(content.split()), " ".join(urls), "", "Source repository" if key == "ourrepo" else "Chưa có PDF"])
    with (output / "TASKS.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ID", "Hạng mục", "Trạng thái", "Người phụ trách", "Hạn", "Tiêu chí hoàn thành"])
        rows = [
            ("01", "Báo cáo PDF + LaTeX", "Có bản hiện tại; cần chốt", "Đúng template, PDF/source khớp, số liệu có nguồn"),
            ("02", "Hướng dẫn cài đặt", "Đã soạn; cần thử máy mới", "Thành viên khác làm theo và chạy thành công"),
            ("03", "Slide PPT/PPTX", "Có dàn ý; chưa có PPTX", "Có tệp slide cuối đã kiểm tra"),
            ("04", "Demo use case", "Có 5 kịch bản; chưa quay", "Mỗi use case một video với kết quả thật"),
            ("05", "Video cài đặt", "Có kịch bản; chưa quay", "Cài môi trường mới và chạy được ứng dụng"),
            ("06", "Code + data + trọng số", "Đã sao chép; checkpoint training tùy chọn", "Đủ tệp cho mọi chức năng sẽ demo"),
            ("07", "Thực nghiệm", "Có kết quả; cần chọn protocol cuối", "Bảng/biểu đồ khớp báo cáo và model"),
            ("08", "PDF tài liệu tham khảo", "Có danh mục; chưa tập hợp PDF", "Có các tài liệu học thuật đã dùng"),
            ("09", "Drive và bảng tổng hợp", "Chưa thực hiện", "Giảng viên mở được mọi tệp; đã cập nhật link"),
            ("10", "Vòng hai sau bảo vệ", "Chờ góp ý", "Code/data/video/report đã sửa theo góp ý"),
        ]
        for ident, title, status, criterion in rows:
            writer.writerow([ident, title, status, "", "", criterion])
    write("DRIVE_SUBMISSION.txt", """
CHỈ THỰC HIỆN SAU KHI NHÓM CHỐT TÀI LIỆU

1. Upload ABSA_Handover (hoặc tên nhóm tự chọn) thành thư mục dự án trên Google Drive.
2. Chia sẻ thư mục gốc cho haipv.expert@gmail.com với quyền xem toàn bộ nội dung.
3. Kiểm tra không có thư mục/tệp con bị hạn chế quyền truy cập ngoài ý muốn.
4. Cập nhật link vào đúng dòng nhóm trong bảng:
https://docs.google.com/spreadsheets/d/1vxEPUsavWvkEVm-Kf7_4O07Gb7irzPppbTM44SNFHYM/edit?gid=0#gid=0
5. Gửi giảng viên link đã kiểm tra và cập nhật Drive khi có phiên bản mới.

Link Drive của nhóm: CHƯA ĐIỀN
Người phụ trách: CHƯA ĐIỀN
Ngày kiểm tra quyền: CHƯA ĐIỀN
Không có thao tác upload/chia sẻ/sửa Google Sheets trong lần chuẩn bị local này.
""")
    with (output / "07_Experiments/OMITTED_FILES.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source", "bytes", "reason"])
        writer.writeheader()
        writer.writerows(omitted)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    status = subprocess.run(["git", "status", "--short"], cwd=ROOT, capture_output=True, text=True, check=False)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(ROOT),
        "source_git_head": git.stdout.strip() if git.returncode == 0 else None,
        "source_git_status": status.stdout.splitlines() if status.returncode == 0 else [],
        "source_basis": "current working tree, including uncommitted edits",
        "include_training_checkpoints": args.include_training_checkpoints,
        "copied_files": copied,
        "omitted_files": omitted,
        "readiness": "draft; see CHECKLIST.md",
    }
    write("MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    # Inventory all final deliverables, including generated guides, for transfer verification.
    checksums = []
    for path in sorted(output.rglob("*")):
        if path.is_file():
            checksums.append(f"{sha256(path)}  {path.relative_to(output).as_posix()}")
    write("SHA256SUMS.txt", "\n".join(checksums))
    print(json.dumps({
        "output": str(output), "copied_files": len(copied),
        "omitted_files": len(omitted), "references": len(entries),
        "total_bytes": sum(p.stat().st_size for p in output.rglob("*") if p.is_file()),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
