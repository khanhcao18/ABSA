# Bản đồ mã nguồn

Lối vào chung hiện tại: `python -m absa --help`. Các lệnh train/evaluate chính vẫn
ở `absa/cli/`; benchmark, smoke test và tiện ích local được giữ trong
`archive/optional_tools.zip`. Các lệnh CLI cũ vẫn import/chạy được trực tiếp từ ZIP.
Dùng `python -m absa restore-tools` để xem/sửa mã phụ chạy local. Lệnh này không khôi phục Colab.


Chạy các lệnh bên dưới từ thư mục gốc dự án. `main.py` chỉ khởi động ứng dụng; các phần triển khai nằm trong package `absa` và các pipeline nghiên cứu.

```text
main.py                    Khởi động Gradio
absa/
  app/
    main.py                Màn hình chính và callbacks
    ui_sections.py         Các tab CSV, hiệu năng, tình trạng mô hình
    analysis_tools.py      So sánh, xử lý CSV và xuất kết quả
    performance.py         Bảng và biểu đồ hiệu năng
    styles.css             Kiểu hiển thị
    examples/reviews.csv   CSV mẫu cho giao diện
  core/
    inference.py           Registry, nạp mô hình và schema dự đoán chung
    preprocessing.py       Ba pipeline tiền xử lý tương thích mô hình
    evaluation.py          Đọc nhãn và tính metric
    legacy_data.py         Tiện ích dữ liệu được giữ từ mã gốc
  models/
    svm.py                 Nạp bundle SVM, kiểm checksum và dự đoán
    lstm.py                LSTM Raw
    attention.py           LSTM + Attention
    joint_share.py         Joint Model Share
    joint_without_share.py Joint Model w/o Share
    utils.py               Chuyển logits sang kết quả dự đoán
  cli/                     Điểm vào cho các lệnh huấn luyện và đánh giá
  paths.py                 Đường dẫn tới tài nguyên của dự án
training/                  Dữ liệu, vòng lặp huấn luyện neural và model factory
transformer_absa/          Pipeline Transformer: train, resume, evaluate, audit
experiment01/              Giao thức và metric dùng cho Experiment 1A
artifacts/neural/          Bốn checkpoint neural dùng khi suy luận
artifacts/svm*/            Bundle SVM và vectorizer
requirements/             Các nhóm thư viện base, dev, training, transformers
archive/                  Công cụ local và bản sao Colab cũ được tách riêng
docs/                     Hướng dẫn, bản đồ mã nguồn và MODEL_AUDIT.md
tests/                     Kiểm tra hồi quy
```

## Tìm đúng chỗ cần sửa

| Công việc | Bắt đầu từ |
| --- | --- |
| Đổi bố cục, nút hoặc nội dung màn hình | `absa/app/main.py`, `absa/app/ui_sections.py` |
| Đổi màu sắc, khoảng cách | `absa/app/styles.css` |
| Sửa đọc CSV, so sánh hoặc xuất dữ liệu | `absa/app/analysis_tools.py` |
| Kiểm tra nạp checkpoint hoặc đầu ra mô hình | `absa/core/inference.py` |
| Kiểm tra kiến trúc neural | `absa/models/` |
| Sửa tham số dòng lệnh | Tệp tương ứng trong `absa/cli/` |
| Sửa vòng lặp huấn luyện neural | `training/engine.py` |
| Sửa huấn luyện hoặc resume Transformer | `transformer_absa/engine.py` |

## Các lệnh thường dùng

Có thể dùng lệnh ngắn như `python -m absa train-transformer --help`. Các lệnh dài dưới đây vẫn tương thích.


```bash
.venv/bin/python main.py
.venv/bin/python -m absa.cli.prepare_experiment_data --help
.venv/bin/python -m absa.cli.train_svm --help
.venv/bin/python -m absa.cli.train_neural --help
.venv/bin/python -m absa.cli.train_transformer --help
.venv/bin/python -m absa.cli.evaluate_trained --help
.venv/bin/python -m absa.cli.run_experiment01 --help
.venv/bin/python -m absa.cli.generate_exp01b_report --help
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

Các lệnh Python trước đây ở thư mục gốc được chuyển vào `absa/cli/`: dùng `python -m absa.cli.<tên_lệnh>` thay cho `python <tên_lệnh>.py`. Tên tham số giữ nguyên. `python main.py` vẫn hoạt động như trước.

## Tài nguyên và tệp được sinh

Dữ liệu gốc ở `datasets/`, bundle SVM ở `artifacts/svm*/`, bốn checkpoint neural ở `artifacts/neural/`. Kết quả nghiên cứu ở `experiments/` và `evaluations/`.

CSV mẫu hiện nằm ở `absa/app/examples/reviews.csv`; thư mục `examples/` ở gốc đã được chuyển vào giao diện.

`archive/optional_tools.zip` chỉ chứa các lệnh local. `archive/colab_legacy.zip` là bản sao độc lập của mã/notebook, kiểm thử Colab và gói cloud cũ; không được import hoặc khôi phục bởi luồng local. Kiểm thử khôi phục checkpoint Transformer được giữ trong `tests/test_transformer_absa.py`.

Các nhóm thư viện ở `requirements/base.txt`, `requirements/dev.txt`, `requirements/training.txt` và `requirements/transformers.txt`. Tệp `requirements.txt` ở gốc chuyển tiếp đến nhóm base để lệnh cài đặt quen thuộc vẫn hoạt động.

Các package `__init__.py` không nạp mô hình. Giao diện gọi `absa.core.inference`, nơi nạp từng mô hình khi cần; các lệnh Transformer dùng trực tiếp pipeline nghiên cứu để tránh phụ thuộc Gradio.
