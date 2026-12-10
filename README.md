# Lăng kính · Vietnamese ABSA

Ứng dụng Gradio phân tích cảm xúc theo khía cạnh trong đánh giá điện thoại tiếng Việt. Hỗ trợ 10 khía cạnh, 3 sắc thái cảm xúc và 4 mô hình có checkpoint thật.

## Chạy trên máy

Yêu cầu **Python 3.11+**. Từ thư mục dự án:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

Mở [http://127.0.0.1:7860](http://127.0.0.1:7860). Lần phân tích đầu cần Internet để tải **tokenizer** `bkai-foundation-models/vietnamese-bi-encoder` từ Hugging Face. App mở giao diện trước, chỉ nạp mô hình khi được chọn và dùng lại mô hình đã nạp. PyTorch tự dùng CUDA nếu có, nếu không dùng CPU.

Không cần `Train.csv`, `Test.csv` hay chỉnh đường dẫn theo hệ điều hành. Các checkpoint mặc định nằm cạnh `inference.py`:

| Lựa chọn | Checkpoint | Ngưỡng mặc định |
| --- | --- | --- |
| CAE · Chia sẻ cảm xúc | `CAE_checkpoint41.pth` | 0,40 |
| BiLSTM | `CAE_checkpoint50.pth` | 0,40 |
| LSTM + Attention | `ATAE_checkpoint20.pth` | 0,25 |
| CAE · Cảm xúc riêng biệt | `CAE_woshare_checkpoint20.pth` | 0,25 |

Mỗi checkpoint giữ nguyên thứ tự nhãn riêng, kích thước embedding, padding 128 token và cách pooling. Lựa chọn Machine Learning trước đây chỉ trả về `0`, nên không xuất hiện trong giao diện khi chưa có mô hình thực.

## Sử dụng

1. Nhập đánh giá hoặc chọn ví dụ có sẵn.
2. Chọn mô hình; tùy chỉnh ngưỡng phát hiện nếu cần. Đổi mô hình sẽ khôi phục ngưỡng mặc định.
3. Bấm **Phân tích đánh giá** để xem khía cạnh, cảm xúc và điểm mô hình. Bảng chi tiết chứa điểm phát hiện khía cạnh, điểm cảm xúc và JSON để kiểm tra.
4. Tab **So sánh mô hình** chạy cả bốn mô hình trên cùng đánh giá với ngưỡng mặc định riêng.

Điểm sigmoid/softmax là đầu ra mô hình, **chưa được hiệu chuẩn thành xác suất đúng**. Điểm giữa các mô hình không biểu thị mô hình nào chính xác hơn. Phân loại ngoài lĩnh vực điện thoại có thể kém phù hợp. Chưa có tập kiểm định đi kèm để chứng minh độ chính xác hoặc chọn mô hình tốt nhất.

Giới hạn 5.000 ký tự/đánh giá. Văn bản dài hơn 128 token sẽ bị cắt và có cảnh báo. Tiền xử lý chuẩn hóa Unicode NFC, chữ thường, emoji, dấu câu, khoảng trắng và tách từ PyVi; giữ chữ số và không tự thay từ viết tắt. Không đổi thuật toán pooling/masking của checkpoint vì thay đổi đó cần đánh giá lại trên dữ liệu kiểm định.

## Cấu hình và triển khai

| Biến môi trường | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `GRADIO_SERVER_NAME` | `127.0.0.1` | Địa chỉ lắng nghe; dùng `0.0.0.0` khi triển khai container |
| `GRADIO_SERVER_PORT` | `7860` | Cổng máy chủ |
| `GRADIO_SHARE` | `false` | Đặt `true` nếu chủ động muốn tạo liên kết Gradio công khai |
| `ABSA_MODEL_DIR` | Thư mục mã nguồn | Thư mục chứa bốn checkpoint |
| `ABSA_TOKENIZER_PATH` | ID Hugging Face ở trên | Thư mục tokenizer đã tải để chạy ngoại tuyến |
| `HF_HOME` | Theo Hugging Face | Thư mục cache tokenizer |

Ví dụ triển khai trên máy chủ:

```bash
GRADIO_SERVER_NAME=0.0.0.0 python main.py
```

Để tải tokenizer vào thư mục riêng trước khi chạy ngoại tuyến:

```bash
python -c 'from inference import get_tokenizer; get_tokenizer().save_pretrained("tokenizer")'
ABSA_TOKENIZER_PATH=./tokenizer HF_HUB_OFFLINE=1 python main.py
```

App không lưu đánh giá vào tệp hay ghi nội dung đánh giá vào log; giao diện hiển thị kết quả trong phiên hiện tại. Tokenizer đã tải và checkpoint được cache dùng chung, kết quả đánh giá không được cache dùng chung. Hàng đợi giới hạn 20 tác vụ và một tác vụ suy luận chạy cùng lúc, dùng chung giới hạn cho phân tích và so sánh. Mặc định không mở liên kết công khai và tắt Gradio analytics. Khi đưa lên Internet, cấu hình HTTPS và xác thực ở lớp triển khai.

Giao diện dùng [Gradio Blocks](https://www.gradio.app/docs/gradio/blocks) và truyền theme/CSS qua `launch()` theo [Gradio 6](https://www.gradio.app/guides/gradio-6-migration-guide).

## Kiểm tra

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
ruff check .
ruff format --check .
```

Bộ kiểm tra không cần Internet: kiểm tra đầu vào, Unicode, trạng thái lỗi, so sánh từng phần, khởi tạo giao diện, khả năng nạp bốn checkpoint, tính nhất quán ngưỡng và xác suất. Các kiểm tra checkpoint dùng token tổng hợp để xác nhận tính tương thích, không đo độ chính xác ngữ nghĩa.

API Python dùng chung với giao diện:

```python
from inference import predict

result = predict("Camera đẹp nhưng pin yếu", model_choice="CAE")
for aspect in result.aspects:
    if aspect["detected"]:
        print(aspect["label"], aspect["sentiment_label"], aspect["aspect_score"])
```

Import `main` không mở máy chủ, tải tokenizer hoặc nạp checkpoint. Điểm vào triển khai là `python main.py`.
