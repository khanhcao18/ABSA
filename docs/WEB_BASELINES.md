# Baseline mới trên web

Chạy từ thư mục gốc bằng `.venv/bin/python -m absa app` hoặc `python main.py`.
Khởi động lại tiến trình web sau khi cập nhật code. Bộ nạp được cache trong tiến trình.

Web nạp trực tiếp các run đã chấm trên 2.217 review Test. Registry nằm ở
`absa/app/baselines.json`, với đường dẫn tương đối, hash checkpoint, tokenizer,
pipeline, điểm Test và ngưỡng chọn trên Dev. Thiếu tài nguyên hoặc hash không
khớp sẽ báo chưa khả dụng, không tự thay bằng checkpoint cũ.

| Model | Run trong `experiments/runs/` | Epoch | Ngưỡng Dev |
| --- | --- | ---: | ---: |
| SVM | `svm_augmented_v1_padding_v2_seed42` | — | 0.12479898396631281 |
| LSTM Raw | `lstm_raw_augmented_v1_padding_v2_wd0_lr3e4_es5_seed42` | 11 | 0.4705685961246491 |
| LSTM + Attention | `lstm_attention_augmented_v1_padding_v2_wd0_lr3e4_es5_seed42` | 10 | 0.5035674035549165 |
| Joint Model Share | `joint_share_augmented_v1_padding_v2_wd0_lr3e4_es5_seed42` | 17 | 0.4839707550406458 |
| Joint Model w/o Share | `joint_without_share_augmented_v1_padding_v2_wd0_lr3e4_es5_seed42` | 14 | 0.5630205959081651 |

Nguồn: `experiments/evaluations/augmented_baselines_phobert_bamibert_test_20261222/`.
Checkpoint neural đã được chọn trên Dev theo ACD per-aspect positive Macro F1;
ngưỡng toàn cục được chọn trên Dev theo Pair Micro F1. Web giữ nguyên cả hai,
không chọn lại theo Test hoặc theo review người dùng.

## Tiền xử lý và dự đoán

`absa/core/serving.py` dùng lại `NeuralPredictor` và `SVMPredictor` của phần đánh
giá. Văn bản gốc đi vào predictor một lần, với `transform_for` tương ứng:

- Hai Joint và LSTM Raw: `neural-original-v1`.
- LSTM + Attention: `attention-training-v1`.
- SVM: `svm-training-v1`, cùng vectorizer đã fit trên Train.

Neural dựng kiến trúc từ config trong `best.pt`, dùng tokenizer lưu trong chính
run, padding/truncation 128 token và mask `masked-v2`. Nhãn đầu ra được đưa về
cùng thứ tự 10 aspect và Positive/Negative/Neutral của phần đánh giá. Inference
dùng CPU, một luồng, giống cấu hình chấm điểm.

SVM phát hiện aspect bằng `decision_function >= ngưỡng Dev`, rồi lấy cảm xúc
từ các classifier đã lưu. Điểm biên phân lớp được xuất ở `aspect_margin`.
Hai cột xác suất của SVM để trống; cảm xúc chưa gán giữ nguyên, không đổi thành
Neutral. Neural xuất điểm sigmoid/softmax như trước.

## Ngưỡng trong giao diện

Phân tích đơn mặc định truyền `None` tới bộ nạp để lấy đúng số thực trong
registry, tránh làm tròn theo bước của slider. Bật **Dùng ngưỡng tùy chỉnh** để
đổi ngưỡng neural. Chuyển model hoặc kiểm tra lại tài nguyên sẽ khôi phục mặc
định Dev. SVM luôn dùng ngưỡng Dev trên biên phân lớp. So sánh và CSV luôn dùng
mặc định Dev cho từng model.

## Tài nguyên và đối chiếu

Khi chuyển sang máy khác, cần chuyển đủ năm thư mục run trong bảng: neural cần
`best.pt`, `config.json`, `tokenizer/`; SVM cần `ML_Model`, `vectorizer_for_ML`,
`metadata.json`. Các trọng số lớn có thể bị Git bỏ qua. Web không cần đọc dữ
liệu Train/Dev/Test để phục vụ review mới.

`ABSA_MODEL_DIR`, `ABSA_SVM_DIR`, `ABSA_TOKENIZER_PATH` vẫn phục vụ các công cụ
legacy; registry mới xác định tài nguyên web. `absa/core/inference.py` giữ bộ
nạp cũ để các đánh giá lịch sử không bị đổi mô hình.

Kiểm tra app và đối chiếu checkpoint thực:

```bash
.venv/bin/python -m pytest -q tools/tests/test_serving_baselines.py tools/tests/test_app.py tools/tests/test_workflows.py
```

Các kiểm tra so quyết định aspect, cảm xúc, điểm số, tokenizer và ngưỡng với
dự đoán Test đã lưu, gồm các câu gần biên quyết định và câu dài cần cắt token.
Tab Model Performance dùng điểm Test của chính năm run đang phục vụ.
