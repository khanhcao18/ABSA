# Experiment 1B on Google Colab

Reuse of the existing full-encoder ABSA trainer and final evaluation. This adds Colab setup and Google Drive persistence; it does not introduce another model architecture or LoRA. No local full training, uploads, commits or pushes are performed.

## Start

1. Upload the generated **exports/absa_colab.zip** to **My Drive/ABSA_Experiment1B/absa_colab.zip** using Google Drive. It includes the exact Train 6,813 / derived Dev 973 / frozen clean Test 2,217, sample IDs, split/audit manifests, actual 1A benchmark/predictions, current CUDA trainer, canonical labels, preprocessing asset hashes and four notebooks. Keep the data/results private and preserve source notices.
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

## Unified sequential notebook

Open **colab/train_all_models.ipynb** to run selected models in order **GoiBERT → PhoBERT → BamiBERT → CafeBERT**. It reuses the existing `absa_colab.zip` unchanged: no replacement ZIP/upload is required. Setup, Drive mount, authentication and minimal dependency installation happen once. The batch runner is embedded in the notebook, so it does not depend on a newly pushed Python file. Four individual notebooks remain available.

Edit `MODELS_TO_TRAIN` in the first configuration cell, then run top to bottom. Default profiles/settings match the individual notebooks. `RESUME_FROM` optionally maps model names to specific last.pt paths; otherwise compatible completed training is skipped and interrupted training resumes into a new attempt. Use `FRESH_MODELS` only for an explicit restart after no epoch checkpoint was saved. No concurrent notebook should write to the same model/output root.

Each training/evaluation runs in its own subprocess. Its CUDA context exits before the next model; the notebook additionally collects Python garbage and clears its CUDA cache. A failed model's logs/checkpoints remain on Drive, and the default continues to the next selected model (`STOP_ON_ERROR=True` changes that). User interruption stops the sequence and preserves committed results. Completed training with missing/partial evaluation is evaluated without retraining; partial evaluation folders are retained and a new retry folder is used.

CafeBERT pending training is skipped with an explicit warning when free VRAM is below the configurable **12 GiB conservative guard**. This guard is an estimate, not a guarantee of fitting. An actual CUDA OOM during smoke/full training is recorded as a memory skip, with original failure logs/checkpoints preserved; host-RAM kills and other errors are reported as failures, not mislabelled as measured GPU OOMs. No automatic LoRA/frozen-encoder fallback occurs. Actual Drive quota and Colab runtime lifetime still limit a sequential session.

After each model, `combined/<UTC-session>/model_status.json` records completion/failure/skip and `benchmark.json`/`benchmark.csv` contains **only verified final evaluations** of selected models, sorted by Pair Micro-F1. Saved predictions are checked against frozen Test IDs/gold labels, and metrics are recomputed before admitting a row. Empty sessions get an empty JSON benchmark without invented CSV scores. Each row retains measured GPU/timing settings; compare timings only under matching hardware. All original per-model outputs stay under `runs/`, `logs/`, `metrics/` and `protocols/` on Drive.

Regenerate the additional notebook without training:

```bash
.venv/bin/python colab/generate_all_notebook.py
```

## Evaluate unchanged pretrained weights without training

`evaluate_zero_shot` loads the pinned PhoBERT or BamiBERT encoder directly, freezes every parameter and never trains an ABSA head. It uses a fixed Vietnamese description for each aspect/status (absent, Positive, Negative, Neutral), mean-pools and normalizes the embeddings, then selects the most similar status per aspect. No templates or thresholds are selected using Test labels.

This is a **zero-shot cosine-similarity baseline**, not a pretrained ABSA classifier. Its F1 measures this specific decoder and description set. These base encoders were not specifically trained for sentence cosine similarity; low scores alone do not establish that their fine-tuned ABSA performance is poor. `protocol.json` records descriptions, model revision, preprocessing and the zero trainable-parameter count.

From the repository root in Colab, after cloning and installing dependencies:

```python
%pip install -q -r colab/requirements-colab.txt "pyvi>=0.1.1,<0.2"
```

For PhoBERT, first install its segmentation dependencies/assets:

```python
from colab import colab_support as support
support.shared.install_missing("phobert", "colab/requirements-colab.txt")
support.authenticate()
!python -m absa.cli.setup_transformers --segmenter
```

Evaluate each encoder on the same 2,217 Test reviews as the old checkpoint evaluator:

```bash
python -m absa.cli.evaluate_zero_shot --model-name bamibert --device cuda \
  --output /content/drive/MyDrive/ABSA_Finetune/zero_shot/bamibert_v1
python -m absa.cli.evaluate_zero_shot --model-name phobert --device cuda \
  --output /content/drive/MyDrive/ABSA_Finetune/zero_shot/phobert_v1
```

Mount Drive before using these output paths. Choose a new output folder per run. Results include `metrics.json`, `predictions.npz`, `per_aspect.csv` and `protocol.json`. All four console F1 values use the same definitions as the old-checkpoint evaluator; similarities themselves are not confidence probabilities. An optional `--limit` is for diagnostics and is recorded as a subset, never as a full Test score. The command works in a Git checkout and is also included in rebuilt Colab ZIPs.
