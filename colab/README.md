# Experiment 1B on Google Colab

Reuse of the existing full-encoder ABSA trainer and final evaluation. This adds Colab setup and Google Drive persistence; it does not introduce another model architecture or LoRA. No local full training, uploads, commits or pushes are performed.

## Start

1. Upload the generated **absa_colab.zip** to **My Drive/ABSA_Experiment1B/absa_colab.zip** using Google Drive. It includes the exact Train 6,813 / derived Dev 973 / frozen clean Test 2,217, sample IDs, split/audit manifests, actual 1A benchmark/predictions, current CUDA trainer, canonical labels, preprocessing asset hashes and four notebooks. Keep the data/results private and preserve source notices.
2. Open https://colab.research.google.com/ → **File → Upload notebook**. Upload one of `colab/train_phobert.ipynb`, `train_bamibert.ipynb`, `train_goibert.ipynb`, `train_cafebert.ipynb` from this workspace. Each notebook is independent.
3. **Runtime → Change runtime type → GPU**; choose **T4** if offered. GPU type and availability depend on your allocation. There is no CPU training fallback or multi-GPU/DDP assumption.
4. For gated model access, use Colab's **Secrets** (key icon), add **HF_TOKEN** with your approved Hugging Face account's Read token, and enable notebook access. Do not put the token in cells, Git URLs, Drive packages or notebook outputs. Model-page access approval is still required independently of token login.
5. Run cells from top to bottom. Authorize `drive.mount('/content/drive')` when prompted. The notebook clones `https://github.com/khanhcao18/ABSA.git` into **/content/ABSA/** using sparse checkout to avoid old checkpoints. It applies the ZIP's verified training-only overlay in that temporary clone, so the current local changes do not have to be pushed first. It does not pull/reset an existing checkout. If GitHub access fails, set **CLONE_GITHUB=False** and rerun: the ZIP contains everything needed without a clone. Remote repository accessibility/content was not certified locally; the package is authoritative.
6. The notebook checks hashes/IDs, installs missing non-Torch dependencies, downloads the pinned encoder, audits preprocessing, performs real bounded CUDA smoke training, then runs full training and final evaluation. All real training/evaluation outputs are on Drive. A new tokenizer overlap stops the notebook and saves a versioned audit; the frozen population is never silently changed.

Official platform reference: https://research.google.com/colaboratory/faq.html (GPU selection, notebook upload, Drive authorization and temporary runtime limits).

## Fixed initial protocol

Maximum 5 epochs, LR 2e-5, effective batch 16, seed 42, max length 128; AdamW weight decay .01, warmup .1, clip 1, sentiment-loss weight 1, dropout .1, patience 2. Full encoder training uses CUDA FP16 autocast/GradScaler and gradient checkpointing. Dynamic padding is for training only. Dev and final evaluation remain float32 with fixed padding for consistent threshold semantics. Dev Pair Micro-F1 alone selects best weights and threshold. No Test tuning; final timing uses batch 1 and 3 passes across these notebooks.

| Notebook | Microbatch | Accumulation |
|---|---:|---:|
| PhoBERT | 8 | 2 |
| BamiBERT | 8 | 2 |
| GoiBERT-M | 8 | 2 |
| CafeBERT | 1 | 16 |

Explicitly change both batch settings before a new experiment if needed, keeping their product 16. Resume requires matching settings. Existing Mac FP32 runs are not continued under a different FP16/dynamic-padding profile. Keep the completed local PhoBERT as its own run; its notebook is available if you deliberately want a fresh CUDA experiment.

Java/VnCoreNLP is installed only for PhoBERT. Official segmentation assets must match the exported hashes. Pretrained downloads and caches stay on temporary `/content/ABSA/experiments/exp01b_sota/cache/`; no weights/tokens are shipped in the ZIP. The compatible Colab Torch/CUDA installation is retained (Torch >=2.6); do not install the Mac application's full dependency stack.

## Persistent paths and recovery

Under `/content/drive/MyDrive/ABSA_Experiment1B/`:

- `runs/<model>_colab_seed42_<UTC-attempt>/`: best.pt, last.pt, tokenizer/, encoder/config.json, config, Dev history/thresholds, verification/status.
- `logs/<attempt>/`: streamed training/evaluation logs and session/package/Git provenance. Failed logs remain available.
- `metrics/<attempt>/`: actual Test metrics, predictions.npz/jsonl (including logits and uncalibrated scores), confusion matrices, comparison tables, PNG/PDF curves.
- `protocols/`: persistent versioned tokenizer/leakage audits and common baseline measurements.
- `smoke_tests/`: bounded Train/Dev smoke logs/config/predictions; verified smoke checkpoint tensors are removed to avoid redundant large files.

**Periodic checkpoint interval is one completed epoch.** `last.pt` includes model, optimizer, scheduler, AMP scaler, RNG, shuffle and history states. It writes a temporary file then replaces the rolling checkpoint. During a new best save, the previous best/metadata are retained until last.pt commits, so a disconnect between those writes can recover the previously committed best/last pair. There is no mid-batch or mid-epoch checkpoint; the interrupted epoch is replayed. No checkpoint exists before epoch 1 completes. Drive I/O/quota failures and disconnects during a remote write can still fail; inspect logs and preserve files rather than assuming success.

After disconnect: reconnect to a GPU runtime, reopen the same notebook, mount the same Drive folder, and rerun cells with **RESUME_FROM='auto'**, **FRESH_RUN=False** and unchanged batch/worker settings. The notebook reuses a compatible complete run; otherwise it finds the latest compatible interrupted run and resumes into a **new** attempt. Older attempts are never overwritten. Smoke runs before resuming on a new runtime. If the runtime still has local files, rerunning the setup is idempotent for the same package.

For manual selection, set `RESUME_FROM=Path('/content/drive/MyDrive/ABSA_Experiment1B/runs/<old-attempt>/last.pt')`. Keep its sibling best/previous_best metadata, tokenizer and encoder. An incomplete run without last.pt requires an explicit **FRESH_RUN=True** restart; partial logs remain. Do not concurrently train the same model/output root. Failed Test evaluation also requires a new EVALUATION folder; no partial results are overwritten.

## Memory / Drive quota

CafeBERT (~559M parameters) is not guaranteed to fit a T4 **or standard Colab host RAM**, especially when restoring full AdamW states. FP16/checkpointing reduce activations, while parameters and optimizer states remain FP32. Run the smoke cell first; if OOM, preserve logs and use a larger GPU/high-RAM runtime. Do not silently freeze layers, switch to LoRA or shorten the input length.

CafeBERT best weights are approximately 2.1 GiB and resumable state approximately 6.3 GiB. Atomic writes, previous-best protection and prior attempts need additional space (roughly 17 GiB checkpoint-write headroom for one CafeBERT attempt). Check **actual Google Drive account quota manually**, not just `disk_usage`, before training. The four runs together may exceed a free Drive account. Clear old attempts only yourself after verifying a successful replacement/download. No automatic deletion of existing full runs occurs.

## Download results to Mac

Open **drive.google.com → My Drive → ABSA_Experiment1B** and download the run, metrics and logs folders. They already persist on Drive; saving the notebook alone does not preserve temporary /content files. Optional `MAKE_RESULTS_ZIP=True` creates a downloadable `<attempt>_results.zip` on Drive using the existing verified exporter. Default ZIP includes best/tokenizer/config/metrics; set `INCLUDE_RESUME_IN_ZIP=True` to include last.pt if quota permits. Packaging adds another copy, so it is disabled by default.

For an optional result ZIP, from your local workspace:

```bash
.venv/bin/python colab/import_results.py \
  --archive ~/Downloads/bamibert_colab_seed42_<actual-attempt>_results.zip \
  --destination experiments/exp01b_sota
```

Replace the placeholder with the actual downloaded filename. This delegates to the existing importer, checking hashes, exact Test IDs/gold labels, checkpoint identity and recomputed prediction metrics, then refusing any existing destination run. Imported GPU timing remains labelled with its measured hardware; it is not a Mac CPU measurement. Existing `generate_exp01b_report.py` combines same-population metrics. Colab GUI actions, authentication, Drive persistence and real GPU execution must be tested in the user's Colab account.

Rebuild without training:

```bash
.venv/bin/python colab/generate_notebooks.py
.venv/bin/python colab/build_export.py
```
