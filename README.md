# ABSA — Phân tích cảm xúc theo khía cạnh

Phân tích review điện thoại tiếng Việt với SVM, LSTM, Attention, Joint Model,
PhoBERT và BAmBERT. Dự án được tổ chức thành **5 thư mục chính**:

```text
ABSA/
├── absa/          Mã nguồn: giao diện, model, train, evaluate và CLI
├── data/          Dữ liệu gốc và trọng số dùng cho ứng dụng
├── experiments/   Các lần chạy, checkpoint fine-tuning, dự đoán và biểu đồ
├── docs/          Hướng dẫn và giải thích phương pháp
└── tools/         Kiểm thử, script, requirements và các gói lưu trữ
```

`main.py`, `README.md`, `pyproject.toml` và `requirements.txt` là các file ở ngoài
cùng. Những thư mục ẩn như `.venv`, `.git` và cache không thuộc cấu trúc mã nguồn.

## Chạy ứng dụng

Dùng Python **3.11+**. Chạy lệnh từ thư mục gốc dự án:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m absa app
```

Nếu đã có `.venv`, chỉ cần chạy lệnh cuối. `python main.py` vẫn hoạt động.

Web dùng **5 baseline với trọng số mới đã đánh giá**: SVM, hai LSTM và hai Joint.
Các run, tokenizer, tiền xử lý, padding `masked-v2` và ngưỡng Dev được cố định trong
`absa/app/baselines.json`. Mặc định phân tích đơn, so sánh và CSV dùng cùng ngưỡng
Dev; chỉ đổi ngưỡng neural khi bật **Dùng ngưỡng tùy chỉnh**. SVM dùng biên phân lớp,
không hiển thị xác suất. Xem [cấu hình web và kiểm tra đối chiếu](docs/WEB_BASELINES.md).

Sau khi cập nhật code, khởi động lại app để nạp bộ trọng số và cấu hình mới.

## Đọc code

| Thư mục | Nội dung |
| --- | --- |
| `absa/models/` | Kiến trúc SVM, LSTM, Attention và hai Joint Model |
| `absa/core/` | Tiền xử lý, nạp trọng số, suy luận, đọc nhãn |
| `absa/app/` | Giao diện Gradio, biểu đồ; CSV mẫu ở `examples/reviews.csv` |
| `absa/cli/` | Các lệnh train/evaluate thường dùng |
| `absa/training/` | Vòng lặp huấn luyện neural cổ điển |
| `absa/transformer_absa/` | Fine-tuning, nạp và đánh giá Transformer |
| `absa/experiment01/` | Metric và tiện ích dùng chung cho nghiên cứu |

Nên đọc [preprocessing.py](absa/core/preprocessing.py) →
[lstm.py](absa/models/lstm.py) → [inference.py](absa/core/inference.py).
Xem [bản đồ mã nguồn](docs/CODE_STRUCTURE.md) để biết sửa chức năng nào ở đâu.

## Các lệnh chính

```bash
.venv/bin/python -m absa --help
.venv/bin/python -m absa train-svm --help
.venv/bin/python -m absa train-neural --help
.venv/bin/python -m absa train-transformer --help
.venv/bin/python -m absa evaluate-transformer --help
.venv/bin/python -m absa experiment2
.venv/bin/python -m absa compare-svm
```

Các lệnh `python -m absa.cli.<tên_lệnh>` cũ vẫn hoạt động. Script train local ở
`tools/scripts/train_transformers_local.sh`; thư viện bổ sung nằm trong
`tools/requirements/`. Xem [hướng dẫn huấn luyện](docs/TRAINING.md).

Các lần train neural mới dùng xử lý padding **masked-v2**, giữ nguyên kiến trúc
baseline. Xem [bộ code dùng chung và phân công train](docs/BASELINE_PADDING_V2.md)
để kiểm tra snapshot và chạy ba baseline / hai Joint trên hai máy.

Train ghép 16.813 dòng, Dev 973 dòng và tokenizer chung đã nằm trong repo. Sau
khi pull và cài `tools/requirements/training.txt`, mỗi người chạy nhóm của mình:

```bash
.venv/bin/python tools/scripts/train_baseline_group.py --group mine --device cpu
.venv/bin/python tools/scripts/train_baseline_group.py --group joint --device cpu
```

Neural dùng Adam với `weight_decay=0` (profile `neural-wd0-v1`). Nếu SVM đã xong,
chạy nhóm của bạn với `--group mine --skip-svm`; các run neural mới được lưu
riêng với hậu tố `wd0`, giữ nguyên kết quả cũ.

`mine` gồm SVM và hai LSTM; `joint` gồm hai Joint model. Các lệnh kiểm tra hash
code/dữ liệu/tokenizer trước khi train và giữ kết quả của từng model riêng.

Hai BERT dùng cùng Train/Dev mới, LR `3e-4`, tối đa 20 epoch, patience 5 theo
Dev pair micro F1. Chia hai máy: bạn chạy PhoBERT, bạn của bạn chạy BamiBERT:

```bash
.venv/bin/python tools/scripts/train_bert.py --model phobert
.venv/bin/python tools/scripts/train_bert.py --model bamibert
```

Cài thư viện và xem cấu hình/đường dẫn kết quả tại
[hướng dẫn train BERT trên hai máy](docs/BERT_SHARED_TRAINING.md).

## Dữ liệu, trọng số và kết quả

| Đường dẫn | Nội dung |
| --- | --- |
| `data/datasets/UIT-ViSFD/` | Train/Test gốc |
| `data/artifacts/neural/` | Bốn checkpoint neural cũ |
| `data/artifacts/svm/` | SVM gốc, có hạn chế rò rỉ Train/Test |
| `data/artifacts/svm-probability/` | SVM chỉ fit Train |
| `experiments/exp01b_sota/runs/` | Checkpoint PhoBERT/BAmBERT sau fine-tuning |
| `experiments/evaluations/` | Các kết quả đánh giá riêng |
| `experiments/exp02_aspect_complexity/results/` | Bảng và biểu đồ Experiment 2 |

`experiment2` giữ bộ checkpoint gốc đã đóng băng; `compare-svm` xuất bảng riêng
bằng SVM chỉ fit Train. Không ghi đè lần chạy cũ. Lịch sử huấn luyện của các neural
checkpoint cũ chưa được xác minh đầy đủ; xem [MODEL_AUDIT.md](docs/MODEL_AUDIT.md).

Dữ liệu, trọng số và kết quả cũ được chuyển nguyên byte. Đường dẫn trong hồ sơ
cũ được dịch sang cấu trúc mới khi đọc, không sửa lại checkpoint hay điểm số.
Xem [bảng chuyển đường dẫn](docs/LAYOUT.md).

## Công cụ phụ và kiểm thử

Các lệnh phụ được giữ trong `tools/archive/optional_tools.zip`, nạp trực tiếp
bởi Python. Để xem/sửa chúng dưới dạng file rời:

```bash
.venv/bin/python -m absa restore-tools
```

Lệnh này chỉ khôi phục công cụ local, không tạo lại Colab. Bản sao Colab cũ nằm
riêng trong `tools/archive/colab_legacy.zip`.

```bash
.venv/bin/python -m pytest tools/tests experiments/exp02_aspect_complexity/tests -q
.venv/bin/ruff check --no-cache .
```
