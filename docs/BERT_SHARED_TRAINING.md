# Chia hai máy train PhoBERT và BamiBERT

Bạn train **PhoBERT**, bạn của bạn train **BamiBERT**. Mỗi model dùng toàn bộ
Train chung 16.813 dòng và Dev 973 dòng; hai máy không chia đôi dữ liệu.

## PhoBERT trên Colab GPU khi Mac train lâu/nóng

Dùng [PhoBERT_Colab.ipynb](../tools/notebooks/PhoBERT_Colab.ipynb): upload một file
này vào Google Colab, chọn GPU runtime và chạy các ô từ trên xuống. Notebook nhúng
mã nguồn cùng Train/Dev, không cần clone repo hay upload thêm CSV. Cấu hình Colab
là **LR 2e-5, tối đa 20 epoch, patience 5**; khác LR mặc định 3e-4 của launcher local.

Notebook kiểm tra GPU, chuẩn bị Java/VnCoreNLP, yêu cầu token Hugging Face được ẩn,
chạy smoke 32 Train / 8 Dev rồi train đầy đủ. Checkpoint và log nằm trong
`MyDrive/ABSA_PhoBERT/`. Khi phiên ngắt, chạy lại cùng notebook và RUN_NAME để
resume từ epoch đã lưu; không đổi precision/batch/recipe khi resume. Chỉ có code
và Train/Dev trong bundle, không có trọng số pretrained hoặc review/nhãn Test.

Tạo lại notebook sau khi sửa mã nguồn hoặc dữ liệu bằng
`.venv/bin/python tools/scripts/build_phobert_colab.py`. Notebook được phân phối
với output trống; việc chạy GPU thật được thực hiện trong tài khoản Colab của bạn.

## Cài đặt sau khi pull

Chạy từ thư mục gốc `ABSA`. Dùng Python 3.11, có thể dùng lại `.venv` hiện tại.

```bash
git pull --ff-only
python3.11 -m venv .venv
```

Máy train **BamiBERT**:

```bash
.venv/bin/python -m pip install -r tools/requirements/bert.txt
```

Máy train **PhoBERT** cần Java/JDK cho VnCoreNLP và các thư viện bổ sung:

```bash
java -version
.venv/bin/python -m pip install -r tools/requirements/transformers.txt
```

Trên Windows dùng `py -3.11 -m venv .venv`, rồi thay `.venv/bin/python` bằng
`.venv\Scripts\python.exe`. BamiBERT không cần Java hoặc cài VnCoreNLP.
Repo giữ nguyên byte khi checkout để hash code/CSV/tokenizer nhất quán giữa các máy.
Nếu dùng GPU NVIDIA, môi trường cần bản PyTorch nhận CUDA của máy đó.
Kiểm tra bằng `.venv/bin/python -c "import torch; print(torch.cuda.is_available())"`.

## Bạn: PhoBERT

```bash
.venv/bin/python tools/scripts/train_bert.py --model phobert
```

Launcher kiểm tra Java, chuẩn bị tài nguyên VnCoreNLP còn thiếu, tải tokenizer
đúng revision và kiểm tra Train/Dev trước khi fine-tune PhoBERT.

## Bạn của bạn: BamiBERT

```bash
.venv/bin/python tools/scripts/train_bert.py --model bamibert
```

Lệnh này chỉ chuẩn bị và train BamiBERT, không tải PhoBERT hoặc VnCoreNLP.
Hai người có thể chạy đồng thời trên hai máy. `--device auto` mặc định ưu tiên
CUDA, sau đó MPS, sau đó CPU. Có thể chọn rõ `--device cuda`, `--device mps`
hoặc `--device cpu`. CPU vẫn được hỗ trợ nhưng cần đo thời gian epoch thực tế.
Giữ máy hoạt động trong lúc train; trên Mac có thể đặt `caffeinate -dimsu`
trước lệnh Python để tránh sleep.

Nếu nguồn pretrained báo lỗi quyền truy cập 401/403, dùng tài khoản Hugging Face
của người train để cấp quyền theo yêu cầu của nguồn và chạy
`.venv/bin/hf auth login`. Không gửi hoặc commit token.

## Recipe đã thống nhất

| Tham số | Giá trị |
| --- | --- |
| Train | `experiments/splits/augmented_v1/train.csv` — 16.813 dòng |
| Dev | `experiments/splits/augmented_v1/dev.csv` — 973 dòng |
| Learning rate đỉnh | **3e-4**, theo cấu hình người dùng chọn |
| Epoch tối đa | **20** |
| Early stopping | **Patience 5**, theo Dev pair micro F1 |
| Microbatch × accumulation | 8 × 2, effective batch 16 |
| Max length | 128 |
| Optimizer | AdamW, weight decay 0.01 |
| Scheduler | Linear warmup 10%, sau đó giảm LR tuyến tính |
| Dropout / clip norm | 0.1 / 1 |
| Seed / precision | 42 / FP32 |
| Gradient checkpointing | Bật |

LR và patience là cấu hình thử nghiệm mới; điểm của các run BERT cũ không phải
kết quả của recipe này. Early stopping xét điểm **cao hơn hẳn** best; điểm bằng
best vẫn tăng bộ đếm, điểm cao hơn reset bộ đếm. `best.pt` giữ epoch tốt nhất,
`last.pt` giữ epoch cuối cùng cùng trạng thái optimizer/scheduler/RNG để resume.

Để giảm bộ nhớ mà giữ effective batch 16, thêm:

```bash
--batch-size 2 --gradient-accumulation-steps 8 --run-tag augmented_v1_lr3e4_es5_micro2
```

Chỉ xem cấu hình/lệnh và kiểm tra hash, không tải model hoặc train:

```bash
.venv/bin/python tools/scripts/train_bert.py --model phobert --dry-run
.venv/bin/python tools/scripts/train_bert.py --model bamibert --dry-run
```

## Dữ liệu và bảo toàn kết quả

Launcher kiểm tra snapshot code và hash dữ liệu đã commit. Trainer nhận
`--data-manifest experiments/splits/augmented_v1/manifest.json`, kiểm tra số dòng,
hash và Train/Dev độc lập dưới preprocessing/tokenizer của model. Các lần train
cũ thiếu `--data-manifest` vẫn kiểm tra bộ dữ liệu Experiment 1A như trước.
Không bỏ kiểm tra hash, sửa nhãn hay tự loại dòng. Train không đọc Test.

Mỗi máy chỉ audit tokenizer của model mình phụ trách; không cần checkpoint
neural cũ, các run của người còn lại hoặc cache Hugging Face của máy khác.
Nếu có đầu vào Train/Dev trùng nhau sau tokenization, launcher dừng trước khi
fine-tune và ghi vị trí cần kiểm tra vào hồ sơ đầu vào.

Run mới có đường dẫn:

```text
experiments/exp01b_sota/runs/phobert_augmented_v1_lr3e4_es5_seed42/
experiments/exp01b_sota/runs/bamibert_augmented_v1_lr3e4_es5_seed42/
```

Console, log và hồ sơ kiểm tra đầu vào nằm tại `experiments/exp01b_sota/logs/`.
Thư mục đã có kết quả sẽ bị từ chối; khi chạy lại dùng `--run-tag` mới.
Không ghi đè hoặc resume run cũ có LR, lịch trình hay bộ dữ liệu khác.

## Kết quả bạn của bạn cần gửi lại

Gửi **nguyên thư mục run BamiBERT**, gồm `best.pt`, `last.pt`, `best.json`,
`config.json`, `data_manifest.json`, `encoder/`, `tokenizer/`, `history.csv/json`,
`batches.csv`, `status.json`, `training_verification.json` và `dev_thresholds/`.
Gửi thêm log và hồ sơ `*_inputs.json` tương ứng. Checkpoint/tokenizer bị Git
ignore, nên `git push` code không chuyển được trọng số; chuyển thư mục run bằng
file nén hoặc dịch vụ lưu trữ riêng. Không gửi `.venv`, cache model hay token.

Chỉ đánh giá Test sau khi chốt lựa chọn trên Dev. Evaluator vẫn kiểm tra protocol
Test đã đóng băng và audit thêm đầu vào của Train/Dev mới dưới tokenizer tương
ứng; nếu có overlap với Test, nó dừng trước khi tính điểm. Khi chuyển run giữa
hai máy, dùng `--train-reference` và `--dev-reference` trỏ đến CSV giống nguyên
byte. Các báo cáo mới ghi dataset ID và hash để phân biệt với run Train 6.813 dòng.

## Khôi phục khi gián đoạn

Ví dụ BamiBERT; giữ cùng hyperparameter và chọn một output mới:

```bash
.venv/bin/python tools/scripts/train_bert.py --model bamibert \
  --resume experiments/exp01b_sota/runs/bamibert_augmented_v1_lr3e4_es5_seed42/last.pt \
  --run-tag augmented_v1_lr3e4_es5_recovered
```

Resume cần `last.pt` cùng checkpoint best tương ứng. Nếu chưa có `last.pt`,
khởi chạy lại với tên run mới sau khi xử lý lỗi. Không đổi lịch trình hoặc tăng
epoch của một run đã hoàn tất để coi như resume cùng thí nghiệm.
