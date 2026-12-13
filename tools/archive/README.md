# Công cụ local và bản sao cũ

## Công cụ local

`optional_tools.zip` chỉ chứa **12 lệnh CLI chạy local**, có SHA-256 của từng file
trong `ARCHIVE_MANIFEST.json`. Không chứa Colab, notebook hay gói cloud.
Các lệnh vẫn chạy trực tiếp từ ZIP:

```bash
.venv/bin/python -m absa.cli.plot_training --help
.venv/bin/python -m absa.cli.setup_transformers --help
.venv/bin/python -m absa.cli.audit_transformer_data --help
```

Để xem/sửa mã local dưới dạng file rời:

```bash
.venv/bin/python -m absa restore-tools
```

Hoặc chỉ khôi phục vào thư mục riêng:

```bash
.venv/bin/python -m absa restore-tools --to /private/tmp/absa-local-tools
```

Lệnh kiểm tra checksum và tất cả xung đột trước khi ghi. File giống hệt được bỏ
qua; file khác nội dung làm lệnh dừng. Lệnh không tạo lại `colab/` hoặc `exports/`.

## Bản sao Colab cũ

`colab_legacy.zip` giữ riêng các file Colab cũ, các kiểm thử riêng cho Colab và gói
`exports/absa_colab.zip` trước đây. Gói này chỉ để lưu lịch sử, không được import
hay sử dụng bởi app, training local, các thí nghiệm hoặc `restore-tools`.
Mỗi file có checksum trong `ARCHIVE_MANIFEST.json` bên trong gói.

Không có dữ liệu, trọng số hay kết quả thí nghiệm nào được chuyển vào hai gói này.
CSV mẫu của giao diện hiện ở `absa/app/examples/reviews.csv`.
