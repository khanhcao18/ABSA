# Experiment 1B — commands and recovery

**New augmented-data runs:** see [the shared BERT guide](../../docs/BERT_SHARED_TRAINING.md).
Use `tools/scripts/train_bert.py --model phobert` on your machine and
`--model bamibert` on your friend's machine. This uses 16,813 Train / 973 Dev,
LR 3e-4, up to 20 epochs and patience 5. Commands below document the historical
6,813-row, LR 2e-5 recipe and are retained for recovery of those existing runs.

Run all local commands from the repository root. Full training is intentionally a manual step. No Transformer smoke score is a benchmark result.

## Verified starting point

Experiment 1A: 6,813 Train / 973 derived Dev; four neural runs completed 20 epochs; SVM completed fitting. Its 2,217 clean Test IDs remain frozen. Original FastText assets remain unavailable. Official Dev (1,112 reviews) was recovered separately from the official archive during 1B and is cached under cache/official_dataset_reference/Dev.csv; it is reference-only and does not replace the active 973-review derived Dev. configs/official_dataset_reference.json records source/hash checks. Do not restore an old Git commit or replace the app checkpoints for this experiment.

## Install and prepare

```bash
.venv/bin/python -m pip install -r requirements/transformers.txt
.venv/bin/python -m absa.cli.setup_transformers --segmenter
.venv/bin/python -m transformer_absa.audit
.venv/bin/python -m absa.cli.audit_transformer_data --models phobert bamibert cafebert
.venv/bin/python -m pytest tests/test_experiment01.py tests/test_transformer_absa.py -q
```

Java 8+ is required for VnCoreNLP; Java 21 was tested locally. The setup downloads only the official JAR and word-segmentation assets. It records hashes and preserves existing files. PhoBERT uses official word segmentation/tone normalization; a documented reversible emoji workaround prevents observed PyJNIus Unicode corruption. BamiBERT/CafeBERT use raw NFC text with their own tokenizers, without segmentation or punctuation/negation removal. Preprocessed strings are cached with preprocessing/asset signatures.

PhoBERT and optional GoiBERT require HF access approval. If needed, accept the repository's conditions on Hugging Face, then run `.venv/bin/hf auth login` in your own terminal. Do not put access tokens in scripts or Git. Model identifiers and immutable revisions are in `transformer_absa/common.py`. Licensed model cards are linked in EXPERIMENT_REPORT.md. Never substitute a different checkpoint silently.

SentencePiece 0.2.1 and Protobuf <7 are pinned because the initially downloaded SentencePiece 0.2.3 generated code required a newer Protobuf runtime. Current pins passed the real CafeBERT tokenizer audit.

## Actual lightweight tests

Four full-width, pretrained MPS runs were tested: PhoBERT and BamiBERT with 4 Train / 4 Dev, batch 1, length 64; and both with 32 Train / 8 Dev, batch 8, length 128, accumulation 2, gradient checkpointing. All used one epoch, two optimizer updates and real pretrained weights. They are under `smoke_tests/`, outside `runs/`. CafeBERT weights were not downloaded; optional GoiBERT weights were not downloaded. No full Transformer training or Transformer Test evaluation was automatically launched.

To run a new bounded smoke test, choose a NEW output:

```bash
.venv/bin/python -m absa.cli.train_transformer --model-name phobert \
  --output experiments/exp01b_sota/smoke_tests/phobert_user_check \
  --smoke --epochs 1 --train-limit 32 --dev-limit 8 \
  --batch-size 8 --gradient-accumulation-steps 2 --max-length 128 \
  --gradient-checkpointing --device mps
.venv/bin/python -m absa.cli.verify_transformer_smoke \
  --run experiments/exp01b_sota/smoke_tests/phobert_user_check --device mps
```

## Resources before full training

The native Mac has 16 GiB unified RAM. The requested batch-8/length-128 profile with gradient checkpointing passed bounded tests on MPS for PhoBERT and BamiBERT. Float32 is the default; no CUDA-specific AMP is enabled on MPS. Seeds are recorded; bitwise reproducibility is not promised for MPS. CPU is tested. CUDA availability is checked but no NVIDIA hardware was available here.

Allow roughly 2.0 GiB for PhoBERT best+last checkpoints and 1.5 GiB for BamiBERT, plus pretrained downloads, tokenizers and any recovery copies (8–10 GiB free disk recommended). GPU/MPS driver allocation samples are not true peak-memory measurements. OS process peak RSS is recorded independently; unified allocations must not be naively added as distinct physical memory.

No full-run time has been measured. Smokes contain warmup and only a few batches, so they are unsuitable for a reliable total-duration estimate. A full epoch has 852 microbatches at batch 8, or 426 accumulated optimizer updates. Inspect its measured duration before forecasting the remaining epochs. The scheduler/early-stopping horizon is fixed in advance. A deliberately rough warmup-heavy linear projection from the recorded batch-8 smokes gives about 53 minutes for PhoBERT and 50 minutes for BamiBERT over five epochs, excluding checkpoint I/O/startup and with no thermal/load guarantee. These are estimates, not observed full-run times; see resource_estimates.json.

CafeBERT has approximately 559M parameters: float32 parameters + gradients + two Adam states alone need about 8.3 GiB before activations/buffers. Full local CafeBERT training is guarded. Prefer a CUDA GPU with 24 GiB or more and ample host RAM; smaller GPUs may still OOM even at microbatch 1. No automatic encoder freezing or LoRA fallback occurs.

## One-command sequential Mac training

This launches FULL training only when you execute it:

```bash
bash scripts/train_transformers_local.sh
```

It trains PhoBERT then BamiBERT sequentially, prevents macOS sleep using `caffeinate`, creates `logs/` before tee, and preserves failed outputs. Defaults: five epochs, LR 2e-5, microbatch 8 × accumulation 2, length 128, AdamW/wd .01, warmup .1, clip 1, SC weight 1, dropout .1, seed 42, patience 2, gradient checkpointing, MPS. A complete run is verified and skipped. An incomplete existing directory stops execution and is never overwritten.

For less memory, explicitly select an alternative configuration with the same effective batch size; use different output names or edit the standalone commands below for separately labelled runs:

```bash
ABSA_RUN_SUFFIX=seed42_micro2 ABSA_MICRO_BATCH=2 ABSA_ACCUMULATION=8 bash scripts/train_transformers_local.sh
```

The script always checks existing run metadata before skipping; keep different hyperparameter experiments in separate directories.

## Standalone full-training commands

PhoBERT:

```bash
.venv/bin/python -u -m absa.cli.train_transformer --model-name phobert \
  --output experiments/exp01b_sota/runs/phobert_seed42 \
  --epochs 5 --learning-rate 2e-5 --batch-size 8 \
  --gradient-accumulation-steps 2 --max-length 128 \
  --weight-decay 0.01 --warmup-ratio 0.1 --clip-norm 1 \
  --sentiment-loss-weight 1 --dropout 0.1 --seed 42 --patience 2 \
  --gradient-checkpointing --device mps
```

BamiBERT:

```bash
.venv/bin/python -u -m absa.cli.train_transformer --model-name bamibert \
  --output experiments/exp01b_sota/runs/bamibert_seed42 \
  --epochs 5 --learning-rate 2e-5 --batch-size 8 \
  --gradient-accumulation-steps 2 --max-length 128 \
  --weight-decay 0.01 --warmup-ratio 0.1 --clip-norm 1 \
  --sentiment-loss-weight 1 --dropout 0.1 --seed 42 --patience 2 \
  --gradient-checkpointing --device mps
```

Optional GoiBERT-M (paper name GoiBERT-large), after access approval:

```bash
.venv/bin/python -m absa.cli.audit_transformer_data --models phobert bamibert cafebert goibert
.venv/bin/python -m absa.cli.train_transformer --model-name goibert \
  --output experiments/exp01b_sota/runs/goibert_seed42 \
  --epochs 5 --learning-rate 2e-5 --batch-size 8 \
  --gradient-accumulation-steps 2 --max-length 128 \
  --gradient-checkpointing --seed 42 --patience 2 --device mps
```

No encoder is trained from scratch. Changing initialization/head/precision/preprocessing should be labelled as a separate experimental condition.

## CafeBERT on Colab CUDA

Upload the current repository code, the two derived CSVs, and Experiment 1A's dataset/protocol/sample-ID metadata. Do not upload your Mac `.venv`, HF tokens or model caches. The trainer validates Train/Dev hashes and does not need the five old checkpoint files. Run from the repository root on the notebook machine:

```bash
python -m pip install -r requirements/transformers.txt
python -u -m absa.cli.train_transformer --model-name cafebert \
  --train experiments/splits/derived_seed42/train.csv \
  --dev experiments/splits/derived_seed42/dev.csv \
  --output experiments/exp01b_sota/runs/cafebert_seed42 \
  --epochs 5 --learning-rate 2e-5 --batch-size 1 \
  --gradient-accumulation-steps 16 --max-length 128 \
  --gradient-checkpointing --seed 42 --patience 2 --device cuda
```

This explicitly uses a smaller microbatch with effective batch 16, float32 and the same other defaults. Replace `cafebert` with `phobert`/`bamibert` to train those on CUDA. PhoBERT additionally needs Java and `python -m absa.cli.setup_transformers --segmenter`. No multi-GPU/DDP or mixed-precision claim is made. Copy the finished run directory (including encoder config, tokenizer, checkpoints and logs) back to your Mac for same-hardware inference comparisons. If training-reference absolute paths differ, keep the recorded metadata intact and use `--train-reference`/`--dev-reference` on evaluation to locate byte-identical CSVs.

## Safe recovery

A failed run is not overwritten. `last.pt` records the last completed epoch, optimizer/scheduler/RNG and shuffle state. Resume into a NEW directory with identical schedule/hyperparameters (example for the PhoBERT defaults):

```bash
.venv/bin/python -m absa.cli.train_transformer --model-name phobert \
  --output experiments/exp01b_sota/runs/phobert_seed42_recovered \
  --resume experiments/exp01b_sota/runs/phobert_seed42/last.pt \
  --epochs 5 --learning-rate 2e-5 --batch-size 8 \
  --gradient-accumulation-steps 2 --max-length 128 \
  --gradient-checkpointing --seed 42 --patience 2 --device mps
```

Resume is at epoch boundaries; an interrupted partial epoch is replayed. Different backends need not be bitwise identical. If no `last.pt` exists, initialization failed before a completed epoch: fix the reported error and start a new directory without `--resume`. Never delete a successful run to reuse its name. Resume also requires the sibling best.pt to match the best epoch recorded by last.pt. If a crash leaves an inconsistent pair, recovery stops rather than silently selecting the wrong model: preserve the artifacts and use an earlier verified consistent copy or start a new run.

## Final evaluation after freezing Dev choices

The preflight manifest certifies exactly which encoders, revisions, maximum lengths and preprocessing signatures were checked. Re-run it if adding GoiBERT or changing tokenization/length. New overlaps create versioned common IDs and actual baseline re-scores, rather than editing Experiment 1A.

After full local PhoBERT/BamiBERT training:

```bash
for model in phobert bamibert; do
  .venv/bin/python -m absa.cli.evaluate_transformer \
    --run "experiments/exp01b_sota/runs/${model}_seed42" \
    --output "experiments/exp01b_sota/metrics/${model}_seed42" \
    --final-test --device mps --batch-size 32 --repeats 3
done
```

CafeBERT after copying its CUDA-trained run back (CPU evaluation is slower but avoids larger MPS allocations):

```bash
.venv/bin/python -m absa.cli.evaluate_transformer \
  --run experiments/exp01b_sota/runs/cafebert_seed42 \
  --output experiments/exp01b_sota/metrics/cafebert_seed42 \
  --train-reference experiments/splits/derived_seed42/train.csv \
  --dev-reference experiments/splits/derived_seed42/dev.csv \
  --final-test --device cpu --batch-size 1 --repeats 3
```

Optional GoiBERT evaluation: use the same command with `goibert_seed42` after its tokenizer audit and full training. No smoke checkpoint is accepted for final Test evaluation. CPU/MPS/CUDA timing metadata are kept separate; do not compare the above different-device/batch timing fields directly.

## Matched efficiency comparison and combined report

After all desired full models are trained, obtain comparable latency on the same CPU/batch/samples (this can be slow for Transformers):

```bash
.venv/bin/python -m absa.cli.benchmark_absa_efficiency --include-baselines \
  --transformer-runs experiments/exp01b_sota/runs/phobert_seed42 \
                     experiments/exp01b_sota/runs/bamibert_seed42 \
  --batch-size 32 --repeats 3 \
  --output experiments/exp01b_sota/metrics/efficiency_cpu_all
.venv/bin/python -m absa.cli.generate_exp01b_report \
  --efficiency experiments/exp01b_sota/metrics/efficiency_cpu_all/efficiency.json
```

Without new full models:

```bash
.venv/bin/python -m absa.cli.generate_exp01b_report
```

The generator accepts only full-model metrics on matching frozen IDs and retains pending entries as null. It produces CSV/JSON/LaTeX tables, actual per-aspect/confusion/size plots, learning curves with explicit smoke labels, and same-hardware efficiency plots. Literature rows are kept in separate files and are not benchmark measurements from our project.
