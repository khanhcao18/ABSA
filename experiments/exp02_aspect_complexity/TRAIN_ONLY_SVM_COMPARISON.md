# So sánh riêng bằng SVM chỉ huấn luyện trên Train

Lệnh này sử dụng **trọng số có sẵn** trong `artifacts/svm-probability/`, chạy suy luận
trên đúng tập Test chung của Experiment 2 rồi tạo một bảng so sánh 7 model riêng.
Không huấn luyện lại, không chọn ngưỡng trên Test, không sửa kết quả Experiment 1
hoặc các bảng/biểu đồ Experiment 2 trước đó.

```bash
cd /Users/khanhcao/github/ABSA
.venv/bin/python -m experiments.exp02_aspect_complexity.compare_train_only_svm
```

Mỗi lần chạy sẽ tạo thư mục mới:
`experiments/exp02_aspect_complexity/results/svm_train_only_<UTC timestamp>/`.
Có thể đặt tên riêng, nhưng tên chưa được sử dụng:

```bash
.venv/bin/python -m experiments.exp02_aspect_complexity.compare_train_only_svm \
  --output experiments/exp02_aspect_complexity/results/svm_train_only_my_run
```

Lần đo đã hoàn thành được lưu ở `results/svm_train_only_01/`.

## Dữ liệu và quy tắc chấm

- Giữ nguyên 2.217 review Test, ID, thứ tự và nhãn thật của `results/run_01/`.
- A: 290 review; B: 907 review; C: 983 review. Cùng 37 review không có khía cạnh
  được hỗ trợ nằm ngoài A/B/C nhưng vẫn được tính trong điểm tổng thể.
- Hash của checkpoint SVM, vectorizer, metadata và Train/Test phải khớp hồ sơ đã lưu.
- Kiểm tra không có văn bản chung giữa Train và Test đang chấm, theo chuẩn hóa văn bản
  và tiền xử lý SVM. Nếu phát hiện trùng, chương trình dừng, không lọc thêm Test để lấy điểm.
- Cả ACD và SC dùng nhãn từ `SVC.predict`. Không thay bằng `predict_proba().argmax()`
  hoặc ngưỡng xác suất 0,5. Nhãn SC gốc được ánh xạ về Positive=0, Negative=1,
  Neutral=2; nhãn chưa xác định vẫn là -1.
- SC Gold dùng dự đoán cảm xúc thô trước khi che bằng kết quả ACD, macro F1 trên ba
  lớp cố định. ACD và PAIR dùng micro F1, cùng `experiment01.metrics.measure`.
- Sáu model khác giữ nguyên dự đoán và ngưỡng. Điểm của checkpoint cũ phải được
  tái tạo đúng trước khi thay hàng SVM trong bảng mới.

## Kết quả xuất

| File | Nội dung |
| --- | --- |
| `REPORT.md` | Bảng 7 model, điểm theo nhóm, SVM gốc/mới, mức thay đổi và giới hạn diễn giải |
| `overall_metrics.csv` | Ba chỉ số tổng thể trên cùng 2.217 review, SVM đã thay bằng bản Train-only |
| `group_metrics.csv` | 7 model × 3 nhóm, ACD Micro F1, SC Gold F1, PAIR Micro F1 |
| `svm_original_vs_train_only.csv` | Hai bản SVM trên toàn Test và từng nhóm A/B/C |
| `svm_change_vs_original.csv` | Chênh lệch có dấu: Train-only trừ bản gốc, đơn vị điểm phần trăm |
| `performance_drop_A_to_C.csv` | Chênh lệch có dấu A trừ C cho từng model |
| `svm_train_only_predictions.npz` | Dự đoán mới, margin ACD, nhãn thật và ID từng review |
| `group_counts.csv`, `group_assignments.csv`, `gold_support_by_aspect.csv` | Phân nhóm và support gốc được giữ nguyên |
| `charts/` | Biểu đồ đường của 7 model và biểu đồ cột SVM gốc/mới; PNG 300 dpi + SVG, nền tối/nền trắng |
| `source_manifest.json`, `protocol.json`, `validation.json` | Nguồn/checksum, giao thức, bằng chứng đầu vào không đổi và trạng thái hoàn tất |

Các cột `_pct` là phần trăm 0–100; `_change_pp` và `_drop_pp` là **điểm phần trăm**.
`validation.json` phải có `status: complete`; nếu thiếu thì lần chạy chưa hoàn tất.

## Giới hạn

Bản SVM này đã được fit trên cả 7.786 review Train chính thức, còn PhoBERT/BAmBERT
được fit với Train/Dev dẫn xuất. Vì vậy tập dùng để tối ưu trọng số giữa các model
không hoàn toàn giống nhau. Lịch sử thành viên tập huấn luyện của các checkpoint
neural cũ vẫn chưa được xác minh.

Hai bản SVM khác nhau cả cách tạo tập huấn luyện và cấu hình hiệu chuẩn xác suất;
không diễn giải toàn bộ mức giảm điểm là ảnh hưởng nhân quả của rò rỉ dữ liệu.
Test đã được dùng để đánh giá trước đó; lần chạy này không dùng điểm Test để chọn
tham số hoặc ngưỡng. Các nhóm có phân bố khía cạnh/cảm xúc khác nhau.

## Kiểm tra

```bash
.venv/bin/python -m pytest experiments/exp02_aspect_complexity/tests/test_train_only_svm.py -q
.venv/bin/ruff check --no-cache experiments/exp02_aspect_complexity
```
