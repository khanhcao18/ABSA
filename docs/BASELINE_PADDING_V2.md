# Train lại baseline từ repo dùng chung

Pull phiên bản mới, cài thư viện và chạy đúng nhóm mô hình. Tokenizer và bộ Train/Dev ghép đều nằm trong các thư mục được Git theo dõi; không cần tải tokenizer từ Hugging Face, giải nén ZIP hoặc tự ghép/chia dữ liệu.

## Cài đặt và kiểm tra

Ví dụ trên macOS/Linux, chạy tại thư mục gốc repo:

```bash
git pull --ff-only
python3.11 -m venv .venv
.venv/bin/python -m pip install -r tools/requirements/training.txt
.venv/bin/python tools/scripts/verify_baseline_code.py
```

Nếu đã có `.venv`, dùng lại môi trường đó và cập nhật requirements. Trên Windows dùng `py -3.11 -m venv .venv` và `.venv\Scripts\python.exe` thay cho `.venv/bin/python`. Phụ thuộc có thể cần Internet khi cài; bước nạp tokenizer và train baseline dùng tài nguyên local.

## Bạn: SVM, LSTM Raw, LSTM + Attention

```bash
.venv/bin/python tools/scripts/train_baseline_group.py --group mine --device cpu
```

Nếu SVM đã train xong, giữ nguyên model đó và chỉ chạy lại hai LSTM:

```bash
.venv/bin/python tools/scripts/train_baseline_group.py --group mine --skip-svm --device cpu
```

## Bạn của bạn: hai Joint model

```bash
.venv/bin/python tools/scripts/train_baseline_group.py --group joint --device cpu
```

Mỗi lệnh kiểm tra snapshot code + dữ liệu + tokenizer, rồi lần lượt train các model của người đó. Hai người có thể chạy đồng thời trên hai máy. Mỗi model được học toàn bộ cùng một Train, dùng chung Dev; không chia đôi dữ liệu theo người.

Chỉ kiểm tra và xem lệnh, chưa train:

```bash
.venv/bin/python tools/scripts/train_baseline_group.py --group mine --dry-run
.venv/bin/python tools/scripts/train_baseline_group.py --group joint --dry-run
```

GPU NVIDIA: thay `--device cpu` bằng `--device cuda`. Mac MPS: dùng `--device mps --allow-nondeterministic` khi backend hỗ trợ packed LSTM. `--device auto` có backward probe và ghi lại fallback sang CPU nếu cần. CPU đã được kiểm tra; chưa có xác nhận chạy thực tế trên MPS/CUDA trong môi trường chuẩn bị này.

Mặc định neural **neural-wd0-v1**: Adam, **weight decay = 0**, tối đa 20 epoch, batch 8, learning rate **3e-4**, early stopping theo **Dev ACD per-aspect positive macro F1, patience 5**, seed 42, embedding ngẫu nhiên có thể học. CLI `train-neural` và lệnh nhóm dùng cùng cấu hình mặc định. Giữ loss, dropout, ngưỡng và tiêu chí chọn checkpoint mặc định của từng baseline. SVM: BoW 10.000 đặc trưng + 20 RBF SVC, C=10, gamma=0,01, bốn job. Nếu cần xác suất cho SVM, thêm `--probability` vào lệnh nhóm `mine`; bước ước lượng xác suất làm tăng thời gian fit.

Bản trước giữ Adam L2 `weight_decay=0.01` từ baseline cũ; run LSTM Raw trên tập ghép bị co embedding và dự đoán gần như cố định. Bản này tắt L2 mặc định cho cả bốn neural model; không thay kiến trúc, không đổi sang AdamW và không sửa trọng số đã train. Thông tin profile, optimizer, norm trọng số và số bộ khía cạnh dự đoán khác nhau trên Dev được lưu theo từng epoch để phát hiện sớm tình trạng không học.

Có thể đổi `--epochs`, `--batch-size`, `--learning-rate`, `--patience`, `--weight-decay`, `--seed`, `--jobs`, `--output-root`. Run-tag mặc định mới là `augmented_v1_padding_v2_wd0_lr3e4_es5`, tách khỏi các run cũ. Dùng `--run-tag` riêng khi thay cấu hình hoặc chạy lại. Launcher kiểm tra toàn bộ thư mục đầu ra trước khi bắt đầu và từ chối ghi đè run đã tồn tại.

Early stopping dừng sau 5 epoch liên tiếp không vượt ACD F1 tốt nhất trên Dev; điểm bằng mức tốt nhất vẫn tính là không cải thiện. Điểm cao hơn reset bộ đếm. `best.pt` giữ checkpoint tốt nhất, `last.pt` giữ epoch cuối đã chạy; `status.json` ghi `early_stopped` và số epoch thực tế. Dùng `--patience 0` để tắt.

Nếu đang chạy lệnh cũ, dừng lệnh đó trước khi cập nhật và khởi chạy lại từ đầu bằng cấu hình mới. Không resume checkpoint đã bị co trọng số để xem như một lần train mới. SVM đã hoàn tất không cần train lại do thay đổi này. Kết quả kiểm tra cấu hình nằm trong `experiments/pilots/neural_wd0_v1/validation.json`; các thử nghiệm chỉ dùng Train/Dev, không đọc Test.

## Kết quả kiểm tra cấu hình trước (LR 0,001)

Hai epoch trên toàn bộ 16.813 Train và 973 Dev, CPU, kích thước baseline đầy đủ. Checkpoint được chọn theo Dev ACD macro F1 và đã nạp lại để đối chiếu kết quả:

| Model | ACD macro F1 (%) | SC end-to-end macro F1 (%) |
| --- | ---: | ---: |
| LSTM Raw | 80,98 | 64,50 |
| LSTM + Attention | 80,00 | 64,82 |
| Joint Share | 81,10 | 67,73 |
| Joint w/o Share | 81,10 | 68,00 |

Raw dùng lần chạy thử hai epoch đã hoàn tất của người dùng, được kiểm tra lại config và checkpoint; ba model còn lại được chạy mới. Cả bốn đều dự đoán nhiều tổ hợp khía cạnh trên Dev, thay vì một đầu ra cố định. Đây là kiểm tra khả năng học của recipe trước khi giảm LR xuống 3e-4 và thêm early stopping; không phải kết quả của mặc định mới, kết quả cuối trên Test hoặc cam kết điểm sau 20 epoch.

## Dữ liệu đã chuẩn bị

| Tập | Đường dẫn | Số dòng |
| --- | --- | ---: |
| Train chung | `experiments/splits/augmented_v1/train.csv` | 16.813 |
| Dev chung | `experiments/splits/augmented_v1/dev.csv` | 973 |
| Hồ sơ nguồn/kiểm tra | `experiments/splits/augmented_v1/manifest.json` | — |

Train gồm **6.813** review từ Train đang dùng và **10.000** review từ `Synthetic_10k.csv`. Không dùng toàn bộ Train gốc 7.786 dòng vì sẽ đưa cả Dev đang giữ lại vào Train. Dev là bản sao nguyên byte của holdout 973 dòng trước đây.

Giữ nguyên comment và nhãn do nguồn cung cấp, không tự sửa cảm xúc hoặc loại review. `index` mới duy nhất và liên tục; cột `source`/`source_index` cho biết nguồn và ID ban đầu. Các trường hợp synthetic từng được đánh dấu cần rà nhãn vẫn được giữ và ghi rõ trong manifest; việc ghép dữ liệu không khẳng định toàn bộ nhãn đã được người kiểm chứng.

Đã kiểm tra Train độc lập với Dev và tập Test sạch 2.217 dòng dưới chuẩn hóa văn bản và các pipeline neural, Attention, SVM. Test không được đưa vào lệnh train. Giữ cùng tập Test sạch để đánh giá tập trung sau khi chọn model/ngưỡng bằng Dev.

## Tokenizer và phiên bản code

Tokenizer được theo dõi tại `data/tokenizers/bkai-vietnamese-bi-encoder/`, kèm manifest identifier, revision và hash. Loader ưu tiên bản này trước cache cũ. Launcher đặt đường dẫn tokenizer chung rõ ràng để biến môi trường riêng trên từng máy không vô tình chọn một bộ khác.

`experiments/baseline_padding_v2/code_manifest.json` kiểm tra hash code, tokenizer và Train/Dev chung. `verify_baseline_code.py` báo lỗi nếu thiếu hoặc có thay đổi. Hai người dùng các file từ cùng lần push; không tự tạo lại Train/Dev hoặc cập nhật snapshot manifest trên từng máy.

Bốn neural baseline dùng `padding_semantics=masked-v2`: packed LSTM/BiLSTM, masked pooling/attention, padding ID ghi theo tokenizer, embedding padding bằng 0 và không nhận gradient. Các tầng, kích thước mặc định, số head, cách chia sẻ SC head, dropout, nhãn và loss giữ nguyên. Checkpoint lịch sử thiếu trường phiên bản và checkpoint weights-only của app dùng `legacy-v1` để tái lập hành vi cũ. Muốn dùng bản sửa cần train một run mới.

Các script `prepare_baseline_data.py` và `freeze_baseline_release.py` dành cho người chuẩn bị phiên bản dữ liệu/code tiếp theo. Người nhận repo chỉ chạy verify và train; không cần chạy lại hai script chuẩn bị.

## Kết quả cần gửi lại

Run nằm trong `experiments/runs/`, tên gồm model, `run-tag` và seed. Neural gửi nguyên thư mục run với `best.pt`, `last.pt`, `config.json`, `history.csv/json`, `best.json`, `status.json`, `batches.csv`, `tokenizer/`. SVM gửi `ML_Model`, `vectorizer_for_ML`, `metadata.json`, `fit_log.csv/json`.

Trọng số/run được `.gitignore` bỏ qua, nên gửi chúng bằng gói riêng hoặc dịch vụ lưu trữ sau khi train. Nếu nạp run từ máy khác để đánh giá, dùng `evaluate_trained --train-reference ... --dev-reference ...` để chỉ đến các CSV giống nguyên byte trên máy nhận.

## Kiểm thử tùy chọn

```bash
.venv/bin/python -m pip install -r tools/requirements/dev.txt
.venv/bin/python -m pytest tools/tests/test_shared_baseline_training.py tools/tests/test_neural_padding.py tools/tests/test_neural_learning.py -q
```

Đánh giá ảnh hưởng của dữ liệu mới và sửa padding bằng các run có ghi phiên bản riêng; không ghi đè kết quả cũ. Khi ablation chỉ xét chia sẻ SC head, cần cùng dropout và cùng quy trình chọn ngưỡng trên Dev cho hai Joint.
