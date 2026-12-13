# Chuyển sang cấu trúc năm thư mục

| Đường dẫn cũ | Đường dẫn hiện tại |
| --- | --- |
| `absa/` | `absa/` |
| `training/` | `absa/training/` |
| `transformer_absa/` | `absa/transformer_absa/` |
| `experiment01/` | `absa/experiment01/` |
| `datasets/` | `data/datasets/` |
| `artifacts/` | `data/artifacts/` |
| `evaluations/` | `experiments/evaluations/` |
| `experiments/` | Giữ nguyên |
| `tests/` | `tools/tests/` |
| `scripts/` | `tools/scripts/` |
| `requirements/` | `tools/requirements/` |
| `archive/` | `tools/archive/` |

`absa/app/examples/` giữ nguyên vị trí. Dự án không có thư mục Colab đang hoạt động.
Thư mục ẩn môi trường/cache/Git không thuộc năm thư mục mã nguồn chính.

## Chạy lệnh

```bash
.venv/bin/python -m absa --help
.venv/bin/python -m absa app
.venv/bin/python -m absa audit-transformers
.venv/bin/python -m absa experiment2
.venv/bin/python -m absa compare-svm
.venv/bin/python -m pytest tools/tests experiments/exp02_aspect_complexity/tests -q
```

Chạy từ thư mục gốc. Các lệnh `absa.cli.*` vẫn dùng được. Lệnh kiểm tra Transformer
trước đây là `python -m transformer_absa.audit`, nay dùng `python -m absa audit-transformers`.

## Dữ liệu và hồ sơ cũ

- Không sửa byte của CSV gốc, checkpoint, dự đoán, metric, báo cáo hay biểu đồ đã lưu.
- `absa/paths.py` chuyển đường dẫn cũ trong metadata sang vị trí hiện tại khi đọc.
  Cả đường dẫn tương đối cũ và đường dẫn tuyệt đối từ tên checkout trước đều được hỗ trợ.
- Giá trị hash của dữ liệu/trọng số/dự đoán vẫn được kiểm tra trên **file thực tế**.
- Các file Python đã được chuyển đường dẫn có phiên bản gốc trong
  `tools/archive/source_snapshots.zip`. Khi kiểm tra hồ sơ thí nghiệm cũ, hash nguồn
  có thể được đối chiếu với bản gốc này. Đây là nguồn lịch sử để kiểm toán;
  không dùng snapshot thay thế CSV, JSON, trọng số hoặc dự đoán bị thiếu/sửa.
- Metric, kiến trúc, tiền xử lý và ngưỡng không được thay đổi để làm khớp số liệu.
  Kiểm tra sau chuyển cấu trúc tái tạo điểm tổng thể và theo nhóm của các model.

Các liên kết file trong tin nhắn/báo cáo lịch sử có thể còn tên đường dẫn cũ;
bảng ở trên chỉ ra vị trí hiện tại. Báo cáo lịch sử được giữ nguyên làm bằng chứng.

## Công cụ và smoke test

Công cụ phụ chạy local nằm trong `tools/archive/optional_tools.zip`. Dùng
`python -m absa restore-tools` để khôi phục chúng vào `absa/cli/`; không khôi phục
Colab. Các kết quả smoke nằm trong `experiments/` và các thư mục con của thí nghiệm,
tách khỏi mã nguồn chính. Chúng là kiểm tra pipeline, không phải kết quả đánh giá chính thức.
