# Rà soát kiến trúc baseline trước khi train lại

**Cập nhật sau rà soát:** các vấn đề padding bên dưới đã được sửa cho run mới
`masked-v2`; checkpoint lịch sử vẫn dùng `legacy-v1`. Xem
[hướng dẫn code dùng chung](BASELINE_PADDING_V2.md). Các phép đo trong tài liệu
này mô tả hành vi trước khi sửa, không phải kết quả của phiên bản train mới.

Phạm vi: mã hiện tại trong `absa/models/`, cách khởi tạo ở `absa/training/models.py`, loss ở `absa/models/utils.py`, và suy luận bằng các checkpoint neural đang phục vụ ứng dụng. Đây là đánh giá triển khai và các phép thử chẩn đoán; chưa huấn luyện kiến trúc mới hoặc đo mức cải thiện trên dataset.

## Nhận định

Năm mô hình có cấu trúc phù hợp để làm baseline. Hai Joint model có biểu diễn riêng theo khía cạnh; dùng chung bộ phân loại cảm xúc không bắt buộc các khía cạnh nhận cùng cảm xúc. Tuy nhiên, nên xử lý padding trước khi train lại bốn neural baseline. LSTM + Attention hiện là attention chung cho cả câu, chưa phải ATAE-LSTM có aspect embedding như bài báo gốc.

| Mô hình | Luồng chính | Nhận xét |
| --- | --- | --- |
| SVM | CountVectorizer unigram, tối đa 10.000 đặc trưng → 20 RBF SVC | Baseline hợp lệ; đầu ra phát hiện và cảm xúc độc lập, có thể không nhất quán. |
| LSTM Raw | Embedding → BiLSTM → mean pooling → 10 đầu phát hiện và 10 đầu cảm xúc | Baseline đơn giản hợp lệ; pooling hiện tính cả padding. |
| LSTM + Attention | Embedding → LSTM một chiều → attention với một query học được → các đầu riêng | Có attention thật, nhưng chung một pooled vector cho mọi khía cạnh và không mask padding. |
| Joint Share | Attention theo từng khía cạnh ở embedding và BiLSTM → sentiment attention → SC head dùng chung | Thiết kế phù hợp ABSA; sentiment attention chưa mask padding. |
| Joint w/o Share | Như trên, thay SC head chung bằng 10 head riêng | Biến thể hợp lý; cùng thiếu sót về padding. |

## P1 — Padding tham gia biểu diễn và attention

- `absa/models/lstm.py`: `forward` nhận mask nhưng không dùng; `lstm_result.mean(dim=1)` lấy trung bình cả vùng padding.
- `absa/models/attention.py`: `forward` không nhận attention mask; attention softmax chạy cả vùng padding.
- Hai Joint model: attention phát hiện khía cạnh đã có mask, nhưng cả sentiment attention ở embedding lẫn ở BiLSTM đều softmax mà chưa mask.
- Các LSTM/BiLSTM vẫn chạy qua phần đệm. Với BiLSTM, chỉ mask đầu ra pooling/attention chưa đảm bảo trạng thái tại token thật không bị tác động bởi padding theo chiều ngược.
- Embedding neural mới hiện không đặt `padding_idx`. Đặt `padding_idx` đúng tokenizer có ích, nhưng riêng thao tác này không thay thế masking và xử lý chiều dài ở RNN.

Hướng sửa cho phiên bản train mới: xử lý chiều dài thật bằng packed sequences hoặc cách tương đương; masked mean cho Raw; masked attention cho Attention; mask cả hai tầng sentiment attention của hai Joint. Luồng train và inference phải dùng cùng hành vi mới. Giữ phiên bản cũ để tái lập checkpoint và kết quả trước đây.

### Phép thử trên checkpoint đang phục vụ

Câu: “Máy chạy ứng dụng rất mượt, bộ nhớ trong là 128 GB, nhưng mức giá quá cao so với những gì tôi nhận được.”

Chạy `eval()`/`inference_mode()` trên CPU, cùng tokenizer và tiền xử lý hiện tại. Với Joint/Raw, câu có 25 token gồm token đặc biệt. Thử padding đến 32 và 128, không cắt nội dung.

| Mô hình | Chênh lệch logit phát hiện lớn nhất | Chênh lệch logit cảm xúc lớn nhất | Số argmax cảm xúc thay đổi trên cả 10 khía cạnh |
| --- | ---: | ---: | ---: |
| LSTM Raw | 7,293899 | 3,041811 | 3 |
| LSTM + Attention | 0,005160 | 0,003561 | 0 |
| Joint Share | 0,671724 | 2,148616 | 3 |
| Joint w/o Share | 1,037374 | 0,302785 | 0 |

Không có quyết định phát hiện khía cạnh nào đổi trong phép thử này. Các argmax trên gồm cả khía cạnh không phát hiện; không được diễn giải thành ba nhãn hiển thị đã đổi. Checkpoint vốn dùng padding cố định 128, nên phép thử chỉ cho thấy độ nhạy với phần đệm, không phải đánh giá chất lượng tại một cấu hình đầu vào mới.

Ở Joint Share, khi padding đến 128 (25 token thật + 103 padding), tổng trọng số sentiment attention ở **tầng BiLSTM** trên vùng padding:

- PERFORMANCE: **94,6203%**.
- STORAGE: **97,8872%**.
- PRICE: **1,0742%**.

Các số này được tính lại đúng phép nhân/softmax trong forward, từ các tensor thu qua forward hook ở chế độ eval. Đây là trọng số attention của một câu và một checkpoint, không phải xác suất dự đoán đúng, tỷ lệ lỗi dataset hoặc bằng chứng đủ để quy toàn bộ lỗi ngữ nghĩa cho padding.

## P2 — Attention chung và tên ATAE-LSTM

`ATAE_LSTM` dùng một query học được để pool câu một lần; không có aspect embedding nối vào token đầu vào. Các head riêng vẫn có thể dự đoán cảm xúc khác nhau, nhưng mọi head nhận cùng biểu diễn câu. Vì vậy đây là LSTM + attention chung hợp lệ, chưa phải ATAE-LSTM theo [Wang và cộng sự, EMNLP 2016](https://aclanthology.org/D16-1058/).

Nếu giữ baseline nhóm đang có, mô tả đúng kiến trúc và sửa padding. Nếu bổ sung aspect embedding/query riêng, ghi thành biến thể mới và đánh giá riêng, thay vì coi là thay đổi không ảnh hưởng kiến trúc.

## P2 — Điều kiện so sánh hai Joint model

Hiện Share dùng dropout 0,5 và ngưỡng mặc định 0,40; w/o Share dùng dropout 0,2 và ngưỡng 0,25. Các khác biệt này không phải lỗi forward, nhưng so điểm hai cấu hình hiện tại chưa cô lập tác động của việc chia sẻ SC head.

- Nếu đánh giá từng baseline khi thêm data: giữ cấu hình từng model giống lần chạy đối chứng của chính model đó.
- Nếu làm ablation để kết luận về chia sẻ tham số: đồng nhất dropout, embedding/init, data, ngân sách train và cách chọn checkpoint; dùng cùng quy trình chọn ngưỡng trên Dev. Ngưỡng tối ưu cuối cùng không bắt buộc bằng nhau nếu cùng quy trình tuning.

## P3 — Tham số không tham gia output

- `embedding_layer_fc` trong hai Joint được khai báo nhưng không gọi trong forward.
- Attention tính `proj`/dropout trên output của module attention, nhưng `ATAE_LSTM.forward` chỉ dùng score để pool lại các hidden state. Nhánh projection/dropout này không tác động tới dự đoán hiện tại.

Các điểm này gây khó đọc/giải thích và có tham số không được học qua loss; chưa phải bằng chứng gây lỗi nhãn. Không nên tự kích hoạt các lớp bỏ không trên checkpoint cũ. Có thể dọn trong phiên bản train mới và ghi rõ thay đổi.

## Phần hợp lý nên giữ

- Mười sigmoid phát hiện khía cạnh phù hợp bài toán nhiều khía cạnh cùng xuất hiện.
- Softmax ba cảm xúc cho mỗi khía cạnh, bỏ qua sentiment `-1` khi khía cạnh vắng mặt, là cách đặt bài toán hợp lệ.
- BCEWithLogits cho phát hiện và cross-entropy cho cảm xúc được dùng đúng loại đầu ra.
- Share/w/o Share khác nhau thực sự ở SC head; không phải chỉ đổi tên model.
- BiLSTM của Joint có ngữ cảnh và attention riêng từng khía cạnh; không cần đổi sang BERT để xử lý những vấn đề triển khai đã nêu.

## Trước khi chia máy train

Chốt một phiên bản code dùng chung sau khi xử lý padding; kiểm tra cùng câu với lượng padding khác nhau cho đầu ra tương đương trong sai số số học, attention không đặt trọng số lên padding, loss/gradient hữu hạn và checkpoint nạp lại đúng. Sau đó mới chạy dài trên bộ dữ liệu đã chốt. Chưa thể dự đoán mức tăng F1 trước khi thực nghiệm.
