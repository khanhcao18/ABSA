# ABSA — Phân tích cảm xúc theo khía cạnh

Dự án phân tích review điện thoại tiếng Việt với 10 khía cạnh và 3 cảm xúc.
Có giao diện Gradio, các model SVM/LSTM/Attention/Joint và pipeline fine-tuning
PhoBERT/BAmBERT. Giao diện hiện dùng 5 model cổ điển; Transformer được chạy qua
pipeline nghiên cứu.

## Bắt đầu

Dùng Python **3.11+**. Nếu chưa có môi trường:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Mở ứng dụng hoặc xem các lệnh chính:

```bash
.venv/bin/python -m absa app
.venv/bin/python -m absa --help
```

`python main.py` và các lệnh cũ `python -m absa.cli.<tên_lệnh>` vẫn dùng được.

## Đọc code ở đâu?

```text
absa/
  models/          Kiến trúc SVM, LSTM, Attention và Joint Model
  core/            Tiền xử lý, nạp checkpoint, suy luận, đọc nhãn
  app/             Giao diện Gradio và examples/reviews.csv
  cli/             Các lệnh train/evaluate thường dùng
training/          Huấn luyện LSTM, Attention và Joint Model
transformer_absa/  Fine-tuning và đánh giá Transformer
experiment01/     Metric và tiện ích dùng chung cho thí nghiệm
experiments/      Các lần chạy, checkpoint mới, Experiment 1 và 2
```

Nên đọc theo thứ tự:
[`preprocessing.py`](absa/core/preprocessing.py) →
[`lstm.py`](absa/models/lstm.py) →
[`inference.py`](absa/core/inference.py).
Bản đồ chi tiết: [docs/CODE_STRUCTURE.md](docs/CODE_STRUCTURE.md).
CSV mẫu cho giao diện: [absa/app/examples/reviews.csv](absa/app/examples/reviews.csv).

## Huấn luyện và đánh giá

Các lệnh chung chuyển tiếp nguyên tham số tới pipeline hiện có. Xem tham số trước
khi chạy; không có lệnh nào tự bắt đầu train khi bạn chỉ mở trợ giúp:

```bash
.venv/bin/python -m absa train-svm --help
.venv/bin/python -m absa train-neural --help
.venv/bin/python -m absa train-transformer --help
.venv/bin/python -m absa evaluate-transformer --help
```

Cài thêm thư viện huấn luyện khi cần, theo [docs/TRAINING.md](docs/TRAINING.md).
Kiến trúc, tiền xử lý, nhãn, ngưỡng và cách tính F1 không đổi khi tinh gọn thư mục.

## Thí nghiệm và kết quả

```bash
.venv/bin/python -m absa experiment2
.venv/bin/python -m absa compare-svm
```

- `experiment2` tái chấm bộ checkpoint gốc đã đóng băng, gồm SVM gốc.
- `compare-svm` tạo một bộ so sánh riêng bằng SVM chỉ fit Train; sáu model khác giữ nguyên.
- Các lần chạy tạo thư mục kết quả mới, không ghi đè kết quả trước.

Xem [Experiment 2](experiments/exp02_aspect_complexity/README.md) và
[so sánh SVM](experiments/exp02_aspect_complexity/TRAIN_ONLY_SVM_COMPARISON.md).

## Dữ liệu và trọng số

| Thư mục | Nội dung |
| --- | --- |
| `datasets/UIT-ViSFD/` | Train/Test gốc |
| `artifacts/neural/` | Bốn checkpoint neural cũ |
| `artifacts/svm/` | SVM gốc, có hạn chế rò rỉ Train/Test |
| `artifacts/svm-probability/` | SVM chỉ fit Train |
| `experiments/exp01b_sota/runs/` | Checkpoint PhoBERT/BAmBERT sau fine-tuning |
| `evaluations/`, `experiments/` | Dự đoán, log, điểm số và biểu đồ |

Lịch sử huấn luyện của neural checkpoint cũ chưa được xác minh đầy đủ. Xem
[MODEL_AUDIT.md](docs/MODEL_AUDIT.md) trước khi diễn giải kết quả như một benchmark độc lập.

## Công cụ phụ

Benchmark, smoke test và các tiện ích **chạy local** được giữ nguyên trong
`archive/optional_tools.zip`. Các lệnh CLI cũ vẫn được Python nạp trực tiếp từ
ZIP, không cần giải nén. Để xem/sửa các file công cụ local:

```bash
.venv/bin/python -m absa restore-tools
```

Lệnh này chỉ khôi phục công cụ local, không tạo lại thư mục Colab. Checksum và
xung đột được kiểm tra trước khi ghi file. Phần Colab đã được tách khỏi dự án
đang chạy; bản sao cũ được lưu riêng trong `archive/colab_legacy.zip`.
Xem [archive/README.md](archive/README.md).

## Kiểm tra

```bash
.venv/bin/python -m pytest tests experiments/exp02_aspect_complexity/tests -q
.venv/bin/ruff check --no-cache .
```
