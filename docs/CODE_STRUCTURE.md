# Bản đồ mã nguồn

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
colab/, kaggle/            Notebook, exporter và công cụ nhận kết quả
artifacts/neural/          Bốn checkpoint neural dùng khi suy luận
artifacts/svm*/            Bundle SVM và vectorizer
requirements/             Các nhóm thư viện base, dev, training, transformers
exports/                  ZIP Colab/Kaggle và thư mục Kaggle được sinh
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
| Sửa nội dung gói cloud | `kaggle/build_export.py`, `colab/build_export.py` |

## Các lệnh thường dùng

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

`exports/kaggle/`, `exports/absa_kaggle.zip` và `exports/absa_colab.zip` được tạo từ mã nguồn bằng hai exporter. Sửa mã nguồn rồi tạo lại gói; các tệp chạy ở gốc của gói cloud chỉ chuyển tiếp vào `absa/cli/` để notebook hiện tại tiếp tục hoạt động.

Các nhóm thư viện ở `requirements/base.txt`, `requirements/dev.txt`, `requirements/training.txt` và `requirements/transformers.txt`. Tệp `requirements.txt` ở gốc chuyển tiếp đến nhóm base để lệnh cài đặt quen thuộc vẫn hoạt động.

Các package `__init__.py` không nạp mô hình. Giao diện gọi `absa.core.inference`, nơi nạp từng mô hình khi cần; các lệnh Transformer dùng trực tiếp pipeline nghiên cứu để tránh phụ thuộc Gradio.
