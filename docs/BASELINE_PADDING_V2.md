# Code dùng chung để train lại baseline — padding v2

Phiên bản: **baseline-padding-v2**, checkpoint mới ghi `padding_semantics=masked-v2` và `pad_token_id` lấy từ tokenizer. Các kiến trúc, kích thước embedding/hidden mặc định, số head, cách chia sẻ SC head, dropout, nhãn, loss và ngưỡng mặc định vẫn giữ nguyên.

## Phần đã sửa

- Bốn neural model dùng packed sequences để LSTM/BiLSTM chỉ chạy trên token thật.
- LSTM Raw lấy mean trên token thật.
- LSTM + Attention loại padding khỏi attention chung; vẫn giữ kiến trúc attention hiện tại.
- Hai Joint loại padding khỏi sentiment attention ở cả embedding và BiLSTM.
- Embedding của padding được giữ bằng 0, không nhận gradient từ token đệm; padding ID được ghi vào cấu hình, không suy đoán lại khi nạp checkpoint.
- Trainer truyền attention mask cho cả bốn model, ghi hash helper padding cùng các mã nguồn liên quan.
- `evaluate_trained` và `NeuralPredictor` dựng lại đúng phiên bản từ config. Các checkpoint cũ thiếu trường phiên bản và checkpoint weights-only của app dùng `legacy-v1` để giữ hành vi lịch sử. Muốn dùng bản sửa, train một run mới; không đổi tên trọng số cũ thành phiên bản mới.

Đầu vào cần có ít nhất một token thật, padding bên phải liên tục; mask không hợp lệ được báo lỗi. Các lớp và shape trong state dict được giữ nguyên.

## Hai người dùng cùng snapshot

Gửi cho nhau file `experiments/baseline_padding_v2/baseline-padding-v2-code.zip` cùng bộ Train/Dev đã chốt. Gói code có tokenizer BKAI cố định, requirements, trainer/evaluator, test padding và tài liệu; không cần chuyển checkpoint cũ để train từ đầu. Giải nén rồi chạy lệnh tại thư mục `ABSA/` trong gói.

Nếu dùng checkout hiện tại thay cho ZIP, cả hai phải đồng bộ mọi file liệt kê trong manifest, kể cả `absa/models/padding.py`. Bản tokenizer trong ZIP nằm ở `.cache/tokenizer/`, được loader hiện tại nhận tự động. Khi chia sẻ qua Git, thư mục cache thường bị ignore, nên cần gửi tokenizer hoặc để loader tải đúng revision đã pin.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r tools/requirements/dev.txt
.venv/bin/python tools/scripts/verify_baseline_code.py
.venv/bin/python -m pytest tools/tests/test_neural_padding.py -q \
  -k 'not missing_checkpoint_version_and_original_serving_weights'
```

Lệnh test trên chạy các kiểm tra padding có thể thực hiện trong gói code không kèm trọng số cũ. Tại repo đầy đủ, chạy toàn bộ `tools/tests/test_neural_padding.py`, `test_training.py`, `test_inference.py` để kiểm tra thêm tương thích checkpoint cũ và train/evaluate end-to-end.

`verify_baseline_code.py` đối chiếu hash file với `experiments/baseline_padding_v2/code_manifest.json`. Nếu khác, đồng bộ lại snapshot trước khi train. Hash Train/Dev thực tế được lưu riêng trong `config.json` của từng run; hai người phải dùng cùng các file dữ liệu, không tự chia lại tập ở mỗi máy.

## Dữ liệu trước khi train đầy đủ

Các lệnh bên dưới nhận đường dẫn qua biến `ABSA_TRAIN_CSV` và `ABSA_DEV_CSV`; thay bằng các file có thật đã chốt chung. Việc sửa padding không sửa nhãn, không ghép Synthetic_10k và không thay đổi split hiện có.

Giữ Dev 973 dòng độc lập. Nếu ghép toàn bộ synthetic sau khi rà nhãn, Train ứng viên là 6.813 dòng Train đang dùng + 10.000 dòng mới, trước khi loại trùng/chỉnh nhãn. Không lấy toàn bộ Train gốc 7.786 dòng để ghép vì sẽ đưa cả Dev đang giữ lại vào Train. Thống nhất các trường hợp trong `experiments/data_audits/synthetic_10k/manual_flags.csv` trước khi đóng băng bộ nhãn.

Các ví dụ dùng khởi tạo embedding ngẫu nhiên như các run baseline mới trước đây; không phải tái lập FastText gốc. SVM giữ BoW + RBF SVC. Nếu cần xác suất trong app, thêm `--probability` khi train SVM.

## Bạn: SVM, LSTM Raw, LSTM + Attention

Các biến dưới đây chỉ là đường dẫn ví dụ; trỏ chúng đến bộ dữ liệu chung đã chuẩn bị:

```bash
export ABSA_TRAIN_CSV=experiments/splits/augmented_v1/train.csv
export ABSA_DEV_CSV=experiments/splits/derived_seed42/dev.csv

.venv/bin/python -m absa train-svm \
  --train "$ABSA_TRAIN_CSV" --dev "$ABSA_DEV_CSV" \
  --output experiments/runs/svm_augmented_padding_v2_seed42 \
  --seed 42 --jobs 4

.venv/bin/python -m absa train-neural --model 'LSTM Raw' \
  --train "$ABSA_TRAIN_CSV" --dev "$ABSA_DEV_CSV" \
  --output experiments/runs/lstm_raw_augmented_padding_v2_seed42 \
  --random-embeddings --epochs 20 --batch-size 8 \
  --learning-rate 0.001 --seed 42 --device cpu

.venv/bin/python -m absa train-neural --model 'LSTM + Attention' \
  --train "$ABSA_TRAIN_CSV" --dev "$ABSA_DEV_CSV" \
  --output experiments/runs/lstm_attention_augmented_padding_v2_seed42 \
  --random-embeddings --epochs 20 --batch-size 8 \
  --learning-rate 0.001 --seed 42 --device cpu
```

## Bạn của bạn: hai Joint model

```bash
export ABSA_TRAIN_CSV=experiments/splits/augmented_v1/train.csv
export ABSA_DEV_CSV=experiments/splits/derived_seed42/dev.csv

.venv/bin/python -m absa train-neural --model 'Joint Model Share' \
  --train "$ABSA_TRAIN_CSV" --dev "$ABSA_DEV_CSV" \
  --output experiments/runs/joint_share_augmented_padding_v2_seed42 \
  --random-embeddings --epochs 20 --batch-size 8 \
  --learning-rate 0.001 --seed 42 --device cpu

.venv/bin/python -m absa train-neural --model 'Joint Model w/o Share' \
  --train "$ABSA_TRAIN_CSV" --dev "$ABSA_DEV_CSV" \
  --output experiments/runs/joint_without_share_augmented_padding_v2_seed42 \
  --random-embeddings --epochs 20 --batch-size 8 \
  --learning-rate 0.001 --seed 42 --device cpu
```

Lệnh ví dụ giữ cấu hình mặc định của từng baseline để so sánh với run cũ của chính nó. Nếu muốn ablation chỉ xét chia sẻ tham số, cần lập run riêng với cùng dropout và cùng quy trình chọn ngưỡng trên Dev.

CPU là đường chạy đã kiểm tra. Có thể thay bằng `--device cuda` nếu có GPU NVIDIA. Với Mac MPS, dùng `--device mps --allow-nondeterministic` khi backend hỗ trợ packed LSTM; máy thực thi lần sửa này không cung cấp MPS/CUDA để kiểm tra phần cứng thật. `--device auto` có probe backward và ghi lại việc fallback sang CPU nếu MPS không hỗ trợ; không hứa tốc độ hoặc kết quả bitwise giống giữa các backend.

## Kết quả cần bàn giao

Gửi nguyên thư mục run neural, gồm `best.pt`, `last.pt`, `config.json`, `history.csv/json`, `best.json`, `status.json`, `batches.csv` và `tokenizer/`. Với SVM, gửi `ML_Model`, `vectorizer_for_ML`, `metadata.json`, `fit_log.csv/json`. Không chỉ gửi riêng file trọng số.

Sau khi nhận run từ máy khác, dùng `evaluate_trained --train-reference ... --dev-reference ...` trỏ đến các CSV giống nguyên byte nếu đường dẫn máy thay đổi. Tất cả lựa chọn checkpoint/ngưỡng dùng Dev; đánh giá Test tập trung sau khi chốt. Sửa padding thay đổi hành vi của model mới, nên kết quả mới cần được gắn phiên bản và không ghi đè bảng kết quả cũ.
