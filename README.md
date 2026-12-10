# Lăng kính · Vietnamese ABSA

Ứng dụng Gradio phân tích cảm xúc theo khía cạnh trong đánh giá điện thoại tiếng Việt. Có **5 mô hình chạy suy luận thật**, 10 khía cạnh và 3 cảm xúc. Giữ giao diện Lăng kính và bốn checkpoint neural ban đầu; bổ sung SVM gốc, CSV hàng loạt, so sánh, phân bố cảm xúc, xuất kết quả và trang Model Performance.

**Phạm vi xác minh:** các checkpoint nạp tương thích và chạy được. Điều đó không chứng minh chúng tái lập điểm trong báo cáo. Sơ đồ LSTM ở slide 24 và phần lý thuyết ATAE trong report có khác biệt với code gốc; xem [MODEL_AUDIT.md](MODEL_AUDIT.md).

## Cài đặt trên macOS

Yêu cầu Python **3.11+**. Python hệ thống 3.9 không phù hợp.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

Nếu `.venv` đã cài sẵn:

```bash
.venv/bin/python main.py
```

Mở http://127.0.0.1:7860. Không tự tạo liên kết công khai. PyTorch dùng CUDA nếu có, nếu không dùng CPU; đã kiểm tra trên macOS Apple Silicon. SVM cần **scikit-learn 1.6.0** đúng phiên bản tạo pickle. Không nạp các pickle người dùng tải lên.

Tokenizer BKAI được tìm theo thứ tự: `ABSA_TOKENIZER_PATH`, `.cache/tokenizer/`, rồi Hugging Face với revision cố định `84f9d9ada0d1a3c37557398b9ae9fcedcdf40be0`. Lần đầu cần Internet nếu chưa có tokenizer. Bản workspace đã có tokenizer cục bộ. SVM không cần tokenizer BKAI hay PyTorch.

## Kiến trúc dự án

| Tệp / thư mục | Vai trò |
| --- | --- |
| `main.py`, `styles.css` | Giao diện và callbacks phân tích một đánh giá |
| `ui_sections.py` | CSV, phân bố cảm xúc, Model Performance, trạng thái mô hình |
| `inference.py` | Registry 5 mô hình, kiểm tra đầu vào, lazy loading và kết quả thống nhất |
| `m_lstm.py`, `demo_cvd.py`, `m_cae.py`, `m_cae_wo_share.py` | Bốn kiến trúc neural tương thích checkpoint |
| `m_ml.py`, `artifacts/svm/` | SVM gốc, fitted CountVectorizer và metadata/checksum |
| `preprocessing.py` | Ba pipeline đầu vào được phiên bản hóa theo source gốc |
| `data.py`, `model_utils.py` | Tiện ích tiền xử lý/nhãn cũ và chuyển logits neural |
| `analysis_tools.py` | So sánh, xử lý CSV, phân bố và xuất dữ liệu |
| `performance.py` | Số liệu báo cáo, biểu đồ và số liệu checkpoint riêng |
| `train_svm.py` | Huấn luyện SVM tái dựng với vectorizer chỉ fit trên Train |
| `evaluate.py`, `evaluation.py` | Đánh giá checkpoint với quy ước metric được ghi rõ |
| `datasets/UIT-ViSFD/` | Train/Test gốc cùng provenance |
| `evaluations/` | Kết quả đo, kiểm tra kiến trúc, nguồn và smoke test |
| `tests/`, `smoke_test.py` | Kiểm tra hồi quy và kiểm thử qua máy chủ thật |

## Năm mô hình

| Tên trong app / tài liệu | Tài nguyên | Triển khai thực tế |
| --- | --- | --- |
| SVM | `artifacts/svm/ML_Model`, `vectorizer_for_ML`, `metadata.json` | CountVectorizer 10.000 đặc trưng; MultiOutputClassifier với 20 SVC RBF, C=10, gamma=0.01, probability=False |
| LSTM Raw | `CAE_checkpoint50.pth` | Embedding 150 → BiLSTM 75 mỗi hướng → mean pooling → 10 đầu ACD và 10 đầu SC; ngưỡng 0.40 |
| LSTM + Attention | `ATAE_checkpoint20.pth` | Embedding 300 → LSTM 128 → bilinear attention với query học được; ngưỡng 0.25 |
| Joint Model Share | `CAE_checkpoint41.pth` | Embedding 150 + BiLSTM; aspect/sentiment attention ở hai tầng; một MLP SC dùng chung; ngưỡng 0.40 |
| Joint Model w/o Share | `CAE_woshare_checkpoint20.pth` | Joint attention; một MLP SC riêng cho từng khía cạnh; ngưỡng 0.25 |

“LSTM Raw” là tên baseline trong report. Kiểm tra code huấn luyện `LSTMBase` gốc và checkpoint xác nhận nó là BiLSTM, **không có Conv1D hay average+max pooling kép trong hình slide 24**. Không thêm tầng vào mô hình đã huấn luyện hoặc đổi trọng số để giả vờ khớp hình. Attention cũng không có bước nối aspect embedding trong phần lý thuyết ATAE của report. Hai khác biệt được công khai trên trang hiệu năng và trong audit.

Các nhãn đầu ra là `BATTERY`, `CAMERA`, `DESIGN`, `FEATURES`, `GENERAL`, `PERFORMANCE`, `PRICE`, `SCREEN`, `SER&ACC`, `STORAGE`; cảm xúc là `Positive`, `Negative`, `Neutral`. Mỗi checkpoint giữ ánh xạ nhãn riêng trước khi chuyển sang schema chung.

**Vắng mặt khác trung tính:** khía cạnh không phát hiện có `detected=false`, `sentiment=null`. SVM gốc có thể phát hiện khía cạnh nhưng classifier SC độc lập trả `-1`: app ghi “Chưa gán nhãn” và cảnh báo, không chuyển thành Neutral hay mượn dự đoán của mô hình khác. SVM không cung cấp xác suất, nên hai trường score là `null`; neural trả sigmoid/softmax chưa hiệu chuẩn.

## Sử dụng và xuất dữ liệu

1. Khi mở app, từng mô hình được thử bằng đánh giá tiếng Việt thật. Danh sách chọn chỉ giữ mô hình vượt kiểm tra; tab **Tình trạng mô hình** giải thích mô hình lỗi. Có nút kiểm tra lại.
2. Nhập/chọn đánh giá; chọn mô hình; bấm **Phân tích đánh giá**. Ngưỡng chỉ áp dụng neural, tự khôi phục theo mô hình; SVM khóa thanh ngưỡng.
3. **So sánh mô hình** chạy cả năm pipeline độc lập, giữ kết quả thành công khi một mô hình lỗi. Hiện khía cạnh, cảm xúc, cả hai score nếu có, thời gian theo mô hình và biểu đồ phân bố.
4. **CSV & phân bố cảm xúc** nhận CSV UTF-8, dấu phẩy phân cách; mặc định cột `comment`, có thể đổi tên cột. Tối đa **100 dòng / 10 MB / 5.000 ký tự mỗi đánh giá**. Dùng `examples/reviews.csv` để thử. Dòng rỗng/sai đầu vào được ghi lỗi riêng, không bỏ mất số dòng.
5. Bấm **Xuất kết quả** để tạo CSV hoặc JSON, rồi tải tệp. Xuất được kết quả đơn, so sánh và hàng loạt. CSV có UTF-8 BOM; nội dung có tiền tố công thức được thêm dấu nháy đơn khi xuất CSV. JSON giữ nguyên văn bản.

Mỗi đánh giá/mô hình xuất **10 dòng quyết định**, bao gồm cả khía cạnh vắng mặt; lỗi xuất một dòng có `error`. Các cột gồm ID dòng, nội dung, mô hình, khía cạnh, detected, cảm xúc, score, thời gian, ngưỡng, cờ cắt văn bản, pipeline và cảnh báo. Lỗi đầu vào không được biểu diễn thành dự đoán.

Biểu đồ chỉ đếm khía cạnh phát hiện, tách mô hình và cảm xúc. `Unassigned` không phải `Neutral`. Thời gian là thời gian pipeline cho một đánh giá, có thể gồm lần tải mô hình đầu; không cộng thời gian lặp lại ở mỗi dòng khía cạnh. Neural xử lý tối đa **128 token** và cảnh báo cắt ngắn; SVM BoW không có giới hạn token này.

Kết quả nằm trong phiên Gradio. Chỉ khi bấm xuất mới tạo tệp tạm trên máy chủ; thư mục xuất được xóa khi tiến trình kết thúc. Gradio dọn bản sao cache định kỳ một giờ. Không ghi nội dung đánh giá vào log chủ động; không có bộ nhớ kết quả dùng chung giữa người dùng. Không coi đây là hệ thống lưu trữ lâu dài.

## Dữ liệu và tiền xử lý

Dữ liệu đã tìm thấy trong checkout ABSA gốc và sao chép **nguyên vẹn** vào `datasets/UIT-ViSFD/`:

- Train: **7.786** đánh giá, Test: **2.224** đánh giá.
- Có các cột `index`, `comment`, `n_star`, `date_time`, `label`; nhãn dạng `{CAMERA#Positive};{BATTERY#Negative};`.
- **Thiếu Dev 1.112 đánh giá** mà report mô tả. Không tạo lại hoặc gộp Test vào Train để bù.
- Checksum và nguồn nằm trong `datasets/UIT-ViSFD/provenance.json`.

Ba transform trong `preprocessing.py`:

- `svm-training-v1`: NFC → chữ thường → xóa dấu câu ASCII → xóa chữ số → PyVi → xóa emoji. Giữ nguyên token có underscore cho fitted BoW; sửa lỗi đường inference cũ xóa underscore sau khi tách từ.
- `neural-original-v1` cho LSTM Raw và hai Joint: NFC → chữ thường → xóa dấu câu ASCII → PyVi → xóa emoji/newline, theo inference gốc. Thiếu các CSV đã tiền xử lý dùng lúc train nên chưa chứng minh đây là toàn bộ pipeline huấn luyện của ba checkpoint này.
- `attention-training-v1`: giữ nguyên `basic`, từ điển slang/regex và lọc Unicode từ code huấn luyện Attention gốc; không chạy PyVi. Chữ số và `!?` được giữ theo source. Regex slang cũ còn hạn chế; không thay âm thầm bằng một bộ chuẩn hóa khác.

## Huấn luyện SVM

App mặc định **tái sử dụng SVM đã huấn luyện của dự án**, không cần train lại. Bộ artifact đã được xác nhận là `MultiOutputClassifier` 20 đầu ra, vectorizer 10.000 chiều và đúng tham số báo cáo.

**Hạn chế của bản gốc:** script gốc nối Train+Test trước khi fit BoW và chia ngẫu nhiên lại dữ liệu không lưu seed/chỉ số. Vì vậy Test.csv không phải holdout độc lập đã được xác minh cho SVM này. Không coi điểm đo lại của nó là điểm tổng quát hóa.

Để tạo một bản SVM mới, dùng cùng BoW + 20 RBF SVC nhưng **chỉ fit Train**, giữ Test và Dev riêng nếu có:

```bash
.venv/bin/python train_svm.py \
  --train datasets/UIT-ViSFD/Train.csv \
  --test datasets/UIT-ViSFD/Test.csv \
  --output artifacts/svm-retrained
```

Nếu có Dev gốc, thêm `--dev /path/to/Dev.csv`. Không có Dev thì không giả lập Dev, không tune trên Test. Script lưu classifier, fitted vectorizer, ánh xạ nhãn, checksum, phiên bản sklearn, các quyết định phương pháp và điểm đánh giá vào bundle mới; từ chối ghi đè thư mục có dữ liệu. Cần ít nhất hai lớp cho mỗi classifier SVC. Kiến trúc 20 classifier độc lập (kể cả lớp SC -1) được giữ theo source; không tự chuyển sang TF-IDF, linear SVM hay pipeline điều kiện khác.

Chọn bản mới bằng:

```bash
ABSA_SVM_DIR=./artifacts/svm-retrained .venv/bin/python main.py
```

Chưa huấn luyện lại các mô hình neural. Muốn tái tạo sơ đồ Conv1D hoặc ATAE trong tài liệu phải có specification thống nhất, tập Dev, cấu hình embedding, train script và checkpoint tương ứng; các trọng số hiện tại không chứng minh những tầng chưa tồn tại.

## Hiệu năng được báo cáo và đo lại

Tab **Model Performance** hiển thị bảng và biểu đồ cột nhóm từ **report bảng 3, trang 13 và slide 39**:

| Model | ACD F1 (%) | SC F1 (%) |
| --- | ---: | ---: |
| SVM | 75.20 | 55.20 |
| LSTM Raw | 78.15 | 60.22 |
| LSTM + Attention | 87.79 | 70.58 |
| Joint Model Share | 91.10 | 69.35 |
| Joint Model w/o Share | **93.40** | **71.60** |

Đây là **số liệu báo cáo**, không phải độ chính xác app vừa đo. Không dùng score của một câu để so sánh độ chính xác mô hình. Bản w/o Share còn khác dropout trong code, nên bảng không đủ để kết luận nhân quả riêng việc chia sẻ tham số.

Đo lại riêng các artifact đang dùng:

```bash
.venv/bin/python evaluate.py
```

Đầu ra mặc định là `evaluations/checkpoint_evaluation.json`; app đọc và hiển thị trong mục riêng. Có `--models 'SVM' 'LSTM Raw'`, `--test`, `--batch-size` và `--limit` cho chẩn đoán (subset được ghi rõ). Số liệu có checksum dataset/checkpoint và cảnh báo nguồn gốc.

Quy ước được ghi rõ: ACD macro trên mảng phẳng binary; SC macro phẳng tính cả -1 như code gốc; đồng thời thêm ACD macro dương theo khía cạnh, SC chỉ trên khía cạnh thật và SC end-to-end với 3 cảm xúc. Các metric này không được gắn nhãn thay thế lẫn nhau.

## Kiểm tra

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

Test thực chạy cả năm artifact với tiếng Việt, nhiều khía cạnh, cảm xúc pha trộn và phủ định; kiểm schema/score chứ không hardcode nhãn đúng cho từng câu. Có kiểm tra Unicode, đầu vào rỗng, thiếu/tamper artifact, threshold, CSV lỗi/từng phần, xuất dữ liệu và train-only vocabulary trên một fixture 400 đánh giá thật. Fixture đó không thay SVM mặc định và không phải kết quả huấn luyện toàn bộ tập.

Sau khi mở máy chủ, chạy smoke test qua API thật:

```bash
.venv/bin/python smoke_test.py
```

Kiểm tra 5 mô hình độc lập, trạng thái mô hình, so sánh, upload CSV, phân bố và tải tệp; lưu bằng chứng tại `evaluations/smoke_test.json`.

## Cấu hình

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `GRADIO_SERVER_NAME` | `127.0.0.1` | Dùng `0.0.0.0` nếu cần lắng nghe từ container |
| `GRADIO_SERVER_PORT` | `7860` | Cổng máy chủ |
| `GRADIO_SHARE` | `false` | Chỉ tạo liên kết công khai khi chủ động đặt `true` |
| `ABSA_MODEL_DIR` | Thư mục mã nguồn | Thư mục 4 checkpoint neural |
| `ABSA_SVM_DIR` | `artifacts/svm` cạnh mã nguồn | Bundle SVM có metadata/checksum |
| `ABSA_TOKENIZER_PATH` | Tự tìm như trên | Tokenizer đã tải để chạy offline |
| `HF_HOME` | Theo Hugging Face | Cache tải tokenizer |
| `ABSA_TORCH_THREADS` | `1` trong evaluate.py | Số thread CPU khi đánh giá |

Để tải tokenizer offline vào thư mục riêng:

```bash
.venv/bin/python -c 'from inference import get_tokenizer; get_tokenizer().save_pretrained("tokenizer")'
ABSA_TOKENIZER_PATH=./tokenizer HF_HUB_OFFLINE=1 .venv/bin/python main.py
```

Ví dụ Python:

```python
from inference import predict

result = predict("Camera đẹp nhưng pin yếu", model_choice="SVM")
for row in result.aspects:
    if row["detected"]:
        print(row["aspect"], row["sentiment"], row["aspect_score"])
```

Các ID API cũ (`CAE`, `LSTM Model`, `LSTM Attention model`, `CAE without share`) vẫn được chấp nhận qua Python. Import `main` không mở server, tải tokenizer hoặc nạp checkpoint. Một hàng đợi suy luận dùng chung cho phân tích, so sánh, kiểm tra mô hình và CSV, giới hạn 20 tác vụ và một tác vụ chạy tại một thời điểm.
