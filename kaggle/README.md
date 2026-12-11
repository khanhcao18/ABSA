# Experiment 1B — private Kaggle GPU package

This package reuses the existing Transformer architecture, canonical labels, metrics and Dev-only threshold/checkpoint selection. It is a new CUDA training profile, not a claim to reproduce the published SOTA pipeline. Local runs/checkpoints are not included or overwritten. The completed local PhoBERT can be retained as a separate measured run; do not retrain it unless you deliberately want a fresh Kaggle condition.

## Files and data

Upload `absa_kaggle.zip` as a **private Kaggle Dataset**. It contains code, four notebooks, model profiles, byte-identical Train 6,813 / derived Dev 973 / common Test 2,217, frozen IDs/manifest, actual 1A benchmark and compact predictions. Raw original Train/Test are included only for integrity/provenance checks. Official Dev 1,112 is not substituted. No pretrained weights, local checkpoints/caches, Gradio code, `.venv`, `.git`, credentials or presentations are included.

`PACKAGE_MANIFEST.json` checks every shipped file. `EXPORT_PROVENANCE.json` records source hashes and portable metadata-path rewrites. The training/metric functions are reused; generated `training/` and `m_ml.py` contain the existing required helper definitions/constants only, without legacy UI/SVM imports.

The dataset authors state research use is allowed; preserve attribution and keep both Dataset and Notebook/output private. Choose an appropriate research/Other license notice rather than claiming CC0. See `TRANSFER_NOTICES.json` and the [official source](https://github.com/LuongPhan/UIT-ViSFD). Pretrained weights and VnCoreNLP binaries are downloaded directly under their own notices; they are not redistributed in this ZIP. PhoBERT/GoiBERT may require access approval. This records source terms, not a blanket legal guarantee for public/commercial redistribution.

## Upload and settings

1. Kaggle **Datasets → New Dataset**: upload `absa_kaggle.zip`, keep visibility **Private**, and retain source/citation notices. Kaggle may expose extracted files instead of the ZIP; the notebooks support both layouts.
2. Create/import one of these notebooks: `train_phobert.ipynb`, `train_bamibert.ipynb`, `train_goibert.ipynb`, `train_cafebert.ipynb`.
3. Use **Add Input** to attach the private package Dataset. Enable **Internet** and select a GPU accelerator in the Notebook settings. GPU availability/quota/account-verification requirements depend on your account.
4. If offered **GPU T4 x2**, selecting it does not pool VRAM or distribute this code: only `cuda:0` is used. DDP/torchrun is intentionally not implemented and multi-process launch is rejected.
5. For gated models, approve access at the model page using your own HF account. Add a Kaggle Secret named **HF_TOKEN** containing a **Read** token from that account and grant this notebook access. Use the Secrets UI (commonly Add-ons/Secrets); do not paste the value into cells or upload Mac login/cache files.

Model pages: [PhoBERT](https://huggingface.co/vinai/phobert-base-v2), [BamiBERT](https://huggingface.co/Qualcomm-AI-Research/BamiBERT), [GoiBERT-M](https://huggingface.co/TwoheartsTechnologies/GoiBERT-M), [CafeBERT](https://huggingface.co/uitnlp/CafeBERT). Identifiers and immutable revisions are in `transformer_absa/common.py`. The optional GoiBERT-M is called GoiBERT-large in the paper.

## Run each notebook

Run cells top to bottom. Each notebook is independent and follows:

1. Inspect actual CUDA GPU/VRAM and fail if CUDA is absent.
2. Copy/extract read-only `/kaggle/input/` data into `/kaggle/working/absa_project`.
3. Install only missing/incompatible **non-Torch** requirements; retain the compatible Kaggle PyTorch/CUDA stack (Torch >=2.6). PhoBERT alone installs Java/py_vncorenlp if needed.
4. Verify package/data hashes and sample IDs; authenticate without printing a token.
5. Download only that encoder/tokenizer. CafeBERT downloads a single weight format, not both `.bin` and `.safetensors`.
6. Audit model-specific processed text and token IDs. Extra overlaps save a versioned proposal and stop; do not silently compare changed populations.
7. Run a real small CUDA smoke: 64 Train / 8 Dev, one epoch, same microbatch/accumulation as full. Verify gradients, optimizer updates, saved/reloaded checkpoint and metrics. Smoke results are not benchmark scores. Verified smoke tensor files are then removed by default to avoid duplicate large files; real logs/config/Dev predictions remain.
8. Full fine-tuning: maximum 5 epochs, LR 2e-5, effective batch 16, length 128, AdamW/wd .01, warmup .1, clip 1, SC weight 1, seed 42, patience 2. Best checkpoint and global threshold use **Dev Pair Micro-F1 only**.
9. After choices are frozen, run final evaluation on the exact common IDs. Dev and final Test inference are **float32**; training uses CUDA FP16 autocast/GradScaler, with FP32 parameters/optimizer states. This distinction is recorded.
10. Generate actual metrics, raw logits, sigmoid/softmax scores (uncalibrated), predictions, confusion matrices and curves. Same-notebook timing separates fresh preprocessing from encoded forward; all notebook Test timings use batch 1, CUDA float32 and 3 passes after warmup. Do not directly compare them with Mac CPU timings.
11. Build a results ZIP and **Save Version with outputs** before closing Kaggle. Download important files promptly; notebook sessions are temporary.

Default full profiles:

| Notebook | Model | Microbatch × accumulation | Training |
| --- | --- | --- | --- |
| train_phobert.ipynb | vinai/phobert-base-v2 | 8 × 2 | CUDA FP16 + gradient checkpointing |
| train_bamibert.ipynb | Qualcomm-AI-Research/BamiBERT | 8 × 2 | CUDA FP16 + gradient checkpointing |
| train_goibert.ipynb | TwoheartsTechnologies/GoiBERT-M | 8 × 2 | CUDA FP16 + gradient checkpointing |
| train_cafebert.ipynb | uitnlp/CafeBERT | 1 × 16 | CUDA FP16 + gradient checkpointing |

Dynamic right-padding is enabled for training, with pinned CUDA transfers. Dev/Test retain fixed max-length padding and float32 inference to replay the selected threshold consistently. DataLoader workers use spawn, with a separate shuffle RNG for epoch-boundary resume. FP16 overflow skips the optimizer/scheduler step and is logged; the scaler state is saved. Nothing silently freezes the encoder or switches to LoRA.

You may explicitly change `MICRO_BATCH` and `ACCUMULATION` while keeping their product 16 **before a fresh run**. Record changes and use a new run name. Resume requires identical schedule/precision/padding/worker settings. `RUN_FULL_TRAINING=False` performs setup/smoke only; also set `RUN_FINAL_EVALUATION=False`. Test must never drive hyperparameter decisions.

## Resume and failures

All outputs live under `/kaggle/working/absa_outputs/`. Each model has its own `RUN_NAME`, logs, run and evaluation folder. Existing successful runs are retained. An incomplete nonempty run is never overwritten.

If interrupted after a completed epoch, save/download `last.pt` **plus sibling `best.pt`, `best.json`, tokenizer/, encoder/, config.json and history**. Attach these later as a private input or restore from saved Notebook outputs. Set `RESUME_FROM` to its `/kaggle/input/.../last.pt` and set a **new RUN_NAME**, preserving the original hyperparameters. Resume is at completed-epoch boundaries, not the interrupted batch. If no last.pt exists, the first epoch was not saved: start a new run. Inconsistent best/last pairs stop safely rather than silently selecting a wrong checkpoint.

The default Kaggle FP16/dynamic-padding profile is a **new run**, not a continuation of a Mac FP32 checkpoint. Such a checkpoint fails the precision/padding consistency guard instead of silently changing the experiment. Keep the completed local PhoBERT; start BamiBERT/GoiBERT/CafeBERT fresh on Kaggle unless you deliberately prepare an exactly matching resume profile.

When a smoke or full run fails, preserve its actual logs/config/checkpoints. Do not mark it complete. Choose a new output name only after diagnosing the error. If Kaggle kills the kernel, unsaved memory state cannot be recovered. Save outputs or download checkpoints between sessions.

## Memory and disk, especially CafeBERT

T4 VRAM is finite; inspect actual memory in cell 1. CafeBERT is about 559M parameters: FP32 weights/gradients/two Adam states alone need roughly 8.3 GiB, plus activations/CUDA buffers. FP16 reduces activation memory, not these FP32 optimizer states. Microbatch 1, accumulation 16, gradient checkpointing are the starting T4 profile, **not a guarantee of fitting**. If it OOMs, keep logs and use a larger GPU; do not silently freeze layers, use LoRA or shorten max length (which would require a new input-leakage audit/protocol).

Default results ZIP includes best weights but omits last.pt/optimizer state. The working run still retains last.pt for recovery. Set `INCLUDE_RESUME_IN_ZIP=True` only if you need it and have enough free disk; packaging checks available space. A CafeBERT best file is around 2.1 GiB, while its resumable state can be around 6.3 GiB; an archive adds another copy. Verified smoke checkpoint tensors are removed before full training to reduce duplicate storage. Caches and pretrained downloads are excluded from results archives.

## Download and use on your Mac (Experiment 1C-compatible)

Download `<model>_kaggle_seed42_results.zip` from the last-cell link or Kaggle's saved Output files. Keep Dataset/Notebook/output private. Extracting/importing must not replace existing local runs.

From your local repository:

```bash
.venv/bin/python kaggle/import_results.py \
  --archive ~/Downloads/phobert_kaggle_seed42_results.zip \
  --destination experiments/exp01b_sota
```

Repeat with BamiBERT/GoiBERT/CafeBERT ZIPs. The importer verifies file hashes, actual saved metrics and identical frozen Test IDs, then copies into `runs/<run_id>/` and `metrics/<run_id>/`. It preserves checkpoint bytes and CUDA hardware metadata; it does not pretend GPU timings are Mac CPU measurements. Existing local `generate_exp01b_report.py` can combine imported results:

```bash
.venv/bin/python generate_exp01b_report.py
```

For **fresh local inference**, pass byte-identical local Train/Dev references and the local VnCoreNLP asset directory when needed; no retraining is necessary:

```bash
.venv/bin/python evaluate_transformer.py \
  --run experiments/exp01b_sota/runs/phobert_kaggle_seed42 \
  --output experiments/exp01b_sota/metrics/phobert_kaggle_cpu_check \
  --train-reference experiments/splits/derived_seed42/train.csv \
  --dev-reference experiments/splits/derived_seed42/dev.csv \
  --vncorenlp-dir experiments/exp01b_sota/cache/vncorenlp \
  --final-test --device cpu --batch-size 1 --repeats 3
```

This is another final evaluation/reproducibility check, not an opportunity to tune on Test. Keep its timings separate. If adding new preprocessing changes the common subset, version/re-score **all** affected models before merging.

## Validation status and limits

The ZIP and notebooks are generated and checked locally, without full Mac training. CPU tiny-model tests exercise actual optimizer/checkpoint/resume logic; they are not NVIDIA smoke results. Real CUDA smoke/full cells must be executed on Kaggle. No CUDA GPU is available on the Mac; FP16/T4 and CafeBERT feasibility remain hardware checks to perform there. DDP is not provided. Existing local experiments and the Gradio app are preserved; no automatic uploads, commits or pushes occur.

## Rebuild this export locally (no training)

```bash
.venv/bin/python kaggle/generate_notebooks.py
.venv/bin/python kaggle/build_export.py
```

The builder replaces only its marked generated `exports/kaggle/` directory and regenerates `exports/absa_kaggle.zip`. It never writes to local experiment run directories. Notebook formatting is optional; generated cells are plain executable Python.
