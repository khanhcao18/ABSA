# Bản đồ mã nguồn

Dự án có đúng năm thư mục lớn: `absa/`, `data/`, `experiments/`, `docs/`, `tools/`.
Chạy `python -m absa --help` từ thư mục gốc để xem các thao tác chính.

```text
absa/
  app/                    Giao diện Gradio
    main.py               Màn hình chính và callbacks
    ui_sections.py        Các tab CSV, hiệu năng, tình trạng model
    analysis_tools.py     Xử lý CSV, so sánh và xuất kết quả
    examples/reviews.csv  CSV mẫu cho giao diện
  core/                   Tiền xử lý, suy luận và nhãn
  models/                 SVM, LSTM, Attention, Joint
  cli/                    Các lệnh train/evaluate
  training/               Huấn luyện neural cổ điển
  transformer_absa/       Pipeline Transformer
  experiment01/           Metric và tiện ích nghiên cứu
  paths.py                Đường dẫn và bộ chuyển đường dẫn cũ
  __main__.py             Lệnh chung: python -m absa

data/
  datasets/               Dữ liệu gốc
  artifacts/              Trọng số neural và bundle SVM

experiments/
  splits/                 Train/Dev dẫn xuất
  runs/                   Các lần train neural
  exp01_main/             Experiment 1 chính
  exp01b_sota/             Transformer: runs, metrics, cache, smoke tests
  exp02_aspect_complexity/ Experiment 2: mã chạy và results
  evaluations/            Các lần đánh giá độc lập
  smoke_*/                Kết quả chạy thử, không phải kết quả chính thức

docs/                     Hướng dẫn, phương pháp và kiểm tra nguồn model

tools/
  tests/                  Kiểm thử local
  scripts/                Script chạy local
  requirements/           Nhóm thư viện base/dev/training/transformers
  archive/                Công cụ phụ, bản sao Colab và nguồn lịch sử
```

## Tìm đúng chỗ cần sửa

| Công việc | Bắt đầu từ |
| --- | --- |
| Sửa giao diện | `absa/app/main.py`, `absa/app/ui_sections.py` |
| Sửa CSV, so sánh hoặc xuất kết quả | `absa/app/analysis_tools.py` |
| Kiểm tra tiền xử lý | `absa/core/preprocessing.py` |
| Kiểm tra nạp trọng số và dự đoán | `absa/core/inference.py` |
| Đọc kiến trúc neural | `absa/models/` |
| Thay tham số dòng lệnh | `absa/cli/` |
| Sửa vòng lặp neural | `absa/training/engine.py` |
| Sửa fine-tuning/resume Transformer | `absa/transformer_absa/engine.py` |
| Xem định nghĩa metric chung | `absa/experiment01/metrics.py` |
| Xem phân nhóm A/B/C | `experiments/exp02_aspect_complexity/evaluation.py` |

Code định nghĩa model và checkpoint trọng số là hai phần riêng. Các checkpoint
fine-tuning mới nằm trong từng thư mục run dưới `experiments/`, không nằm trong
`absa/models/`.

Các nguồn `training`, `transformer_absa`, `experiment01` được gom vào `absa/`;
điểm vào ABSA vẫn hỗ trợ các tên import lịch sử để không đổi định danh module của
checkpoint cũ. Dùng các lệnh `python -m absa ...` thay vì gọi module nghiên cứu từ
thư mục gốc theo đường dẫn cũ. Xem [LAYOUT.md](LAYOUT.md) để chuyển đường dẫn.
