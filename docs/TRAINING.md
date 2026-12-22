# Reproducible Vietnamese ABSA training

## Current padding update

New neural training defaults also use **Adam with weight decay 0** under the
`neural-wd0-v1` profile, batch 8 and learning rate **3e-4**. Early stopping
monitors Dev ACD per-aspect positive macro F1 by default, with **patience 5**. This replaces the old
L2=0.01 reconstruction default, which collapsed random embeddings in the
augmented-data LSTM run. Explicit `--weight-decay` remains available for separate
experiments. The group launcher supports `--skip-svm` to retain a completed SVM.

New neural runs use **masked-v2**: packed LSTM/BiLSTM sequences, masked pooling
and attention, and the tokenizer's recorded padding ID. Layers, dimensions,
heads and losses are unchanged; the current training defaults are listed above. Historical checkpoints
without this metadata retain **legacy-v1** behavior when loaded. See
[the shared baseline training guide](BASELINE_PADDING_V2.md) for the verified
code snapshot and the split of work between the two training machines.

Implemented and tested on 2026-12-11. These commands train models independently from fresh weights. They do not replace the application's model artifacts.

## What existed and what was missing

| Model | Before this implementation | Now |
| --- | --- | --- |
| SVM | Working `absa/cli/train_svm.py`, fitted BoW + 20 RBF SVCs, metadata/evaluation | Retained; added split-overlap guards, fit-stage CSV/JSON logs, Dev support, and explicit final-Test access |
| LSTM Raw | BiLSTM architecture and inference checkpoint; loss computed but discarded | Real forward/loss/backward/Adam loop, Dev evaluation and checkpoints |
| LSTM + Attention | LSTM + learned-query bilinear attention; loss discarded | Same architecture is trainable; no invented aspect-concatenation ATAE layers |
| Joint Model Share | Two-level aspect/sentiment attention, shared SC MLP; loss discarded | Same model is trainable with shared sentiment parameters |
| Joint Model w/o Share | Same joint attention, ten separate SC MLPs; loss discarded | Same model is trainable with independent sentiment parameters |

No complete neural training runner or epoch-history/curve pipeline existed in this repository. The old external `ABSA` checkout is no longer present. Historical strict-load/parity evidence is retained under `experiments/evaluations/`; the report-linked public source could not be retrieved during this audit. A machine-readable audit is saved in `experiments/training_audit.json`.

## Existing checkpoints and provenance

| Serving artifact | Verified architecture | Filename epoch status |
| --- | --- | --- |
| `CAE_checkpoint50.pth` | 64,001×150 embedding, BiLSTM 75/direction, temporal mean pooling, ten ACD + ten SC MLPs | `50` is unverified |
| `ATAE_checkpoint20.pth` | 64,000×300 embedding, unidirectional LSTM 128, learned-query bilinear attention | `20` is unverified |
| `CAE_checkpoint41.pth` | 150-d embedding + BiLSTM, attention at embedding/LSTM levels, shared SC MLP | `41` is unverified |
| `CAE_woshare_checkpoint20.pth` | Joint attention with ten separate SC MLPs, code dropout 0.2 | `20` is unverified |

All four files contain **weights-only state_dicts**, with no epoch counter, optimizer state, seed, original split membership or training history. Numbers plausibly denote epoch counters, but the filenames alone cannot establish that. New checkpoints explicitly store their actual `epoch`, config, mappings, source hashes and Dev selection metrics; `epoch_0002.pt` means the second epoch of that recorded run.

The original report specifies Adam, L2/weight decay 0.01, gradient clipping 5 and SC loss weight 1, and SVM C=10/gamma=0.01/RBF. Original learning-rate, batch-size/epoch choices and full training-run provenance cannot be recovered from the weights. The initial reconstruction used LR 0.001, 20 epochs and batch size 32; the current shared profile uses batch 8 and L2=0 as described above. These are **documented reconstruction choices**, not recovered historical facts.

LSTM Raw retains the original source's BiLSTM + mean pooling, which differs from the Conv1D + average/max pooling drawing in slide 24. The Attention code has no concatenated aspect embedding despite the theoretical ATAE discussion. This implementation preserves the existing architectures; it does not claim to resolve those source-material differences by renaming them.

## Data: originals remain immutable

Available original raw copies:

- `data/datasets/UIT-ViSFD/Train.csv`: **7,786** reviews.
- `data/datasets/UIT-ViSFD/Test.csv`: **2,224** reviews.
- **Original Dev.csv is missing** (report describes 1,112 Dev reviews).

The Train/Test audit found **5 shared normalized texts**, and **7 shared texts under Attention preprocessing**. A final evaluation must address those overlaps; blindly reporting all 2,224 rows as unseen data would be misleading.

If the original Dev is recovered, provide its path directly and keep the original Train/Dev/Test files intact. The trainer refuses Train/Dev overlap.

If Dev cannot be recovered, explicitly create a **new, derived holdout from Train only**:

```bash
.venv/bin/python -m absa.cli.prepare_experiment_data \
  --train data/datasets/UIT-ViSFD/Train.csv \
  --output experiments/splits/derived_seed42 \
  --dev-fraction 0.125 --seed 42
```

This command writes new `train.csv`, `dev.csv` and `manifest.json`. It does not read Test or overwrite original datasets. Equivalent reviews are grouped using NFC/case/whitespace normalization and all three model preprocessing transforms, so differently punctuated/segmented copies cannot cross Train/Dev. Manifest records source row positions, hashes and seed. This derived Dev is **not** the missing original Dev and does not reproduce the report's 7:1:2 dataset counts.

For the commands below, prepare this directory once. To use a recovered original Dev, substitute the original Train and Dev paths instead.

## Installation

From the project root, Python 3.11+:

```bash
.venv/bin/python -m pip install -r tools/requirements/training.txt
```

Training dependencies add Matplotlib and tqdm. Existing app installation and serving commands remain valid.

## Embedding initialization: make the choice explicit

The original FastText initialization/alignment assets are missing. **Do not extract learned embeddings from the old task-trained checkpoints to claim a clean experiment**: their training membership is not fully known.

Choose one:

- `--random-embeddings`: seeded, trainable random vectors. This is a valid **random-embedding baseline**, not a reproduction of the report's FastText run.
- `--embedding-matrix /path/to/aligned.npy`: external pretrained matrix already aligned to the pinned BKAI token IDs. Shape and finiteness are checked and the file hash is saved. You must establish the token-ID alignment and external data provenance. Use `--embedding-dim` if its width differs from the model's default.

By default embeddings are trainable; `--freeze-embeddings` fixes them. The serving Attention constructor originally freezes a supplied embedding. Training makes this choice explicit because freezing random vectors and freezing pretrained FastText are different experimental conditions.

No pretrained FastText claim is made for the smoke runs or the example commands below.

Preprocessing is versioned per model: SVM uses its recovered training transform; Attention uses the recovered Attention training functions; LSTM Raw and both Joint models use the original inference transform because their original preprocessed training CSVs are missing. The latter is an explicit reconstruction choice, not proof of the old training preprocessing. Tokenizer snapshots, source hashes and library versions are saved for new runs.

## Train each neural model independently

These are full-run commands for you to launch after reviewing cost. **They were not executed as full runs during implementation.** Each output directory must be new/empty.

LSTM Raw:

```bash
.venv/bin/python -m absa.cli.train_neural --model 'LSTM Raw' \
  --train experiments/splits/derived_seed42/train.csv \
  --dev experiments/splits/derived_seed42/dev.csv \
  --output experiments/runs/lstm_raw_seed42 \
  --random-embeddings --epochs 20 --batch-size 8 \
  --learning-rate 3e-4 --patience 5 --device cpu --seed 42
```

LSTM + Attention:

```bash
.venv/bin/python -m absa.cli.train_neural --model 'LSTM + Attention' \
  --train experiments/splits/derived_seed42/train.csv \
  --dev experiments/splits/derived_seed42/dev.csv \
  --output experiments/runs/lstm_attention_seed42 \
  --random-embeddings --epochs 20 --batch-size 8 \
  --learning-rate 3e-4 --patience 5 --device cpu --seed 42
```

Joint Model Share:

```bash
.venv/bin/python -m absa.cli.train_neural --model 'Joint Model Share' \
  --train experiments/splits/derived_seed42/train.csv \
  --dev experiments/splits/derived_seed42/dev.csv \
  --output experiments/runs/joint_share_seed42 \
  --random-embeddings --epochs 20 --batch-size 8 \
  --learning-rate 3e-4 --patience 5 --device cpu --seed 42
```

Joint Model w/o Share:

```bash
.venv/bin/python -m absa.cli.train_neural --model 'Joint Model w/o Share' \
  --train experiments/splits/derived_seed42/train.csv \
  --dev experiments/splits/derived_seed42/dev.csv \
  --output experiments/runs/joint_without_share_seed42 \
  --random-embeddings --epochs 20 --batch-size 8 \
  --learning-rate 3e-4 --patience 5 --device cpu --seed 42
```

Additional controls: `--patience N` (default 5; 0 disables early stopping), `--weight-decay 0` (current default), `--sentiment-weight 1`, `--clip-norm 5`, `--threshold`, `--selection-metric`, `--freeze-embeddings`, `--dropout`, `--threads`, `--save-every N`, embedding/Attention hidden dimensions, `--smoke` and `--quiet`. `--smoke` labels and bounds a run to at most 400 Train / 64 Dev reviews and three epochs. Use `--help` for all arguments.

The forward loss is the original source's **sum of per-aspect mean BCEWithLogits losses plus the weighted sum of per-aspect sentiment CE losses**. SC loss ignores missing gold aspects (`-1`) and never treats absence as Neutral. Empty SC masks yield a differentiable zero loss instead of NaN. Epoch loss is the sample-weighted average of batch losses; this definition is stored with each run.

Each batch performs zero_grad → forward → both losses → backward → finite-gradient check/clipping → Adam step. Development evaluation uses eval mode and no gradients. Test is not opened. Best selection defaults to **Dev per-aspect positive-class macro ACD F1**; `--selection-metric` can select any explicitly named metric in `absa/core/evaluation.py`. Early stopping monitors the same selection metric: five consecutive epochs without a strictly higher score stop the run. Equal scores count toward patience; a new best resets it. `best.pt` keeps the selected epoch and `last.pt` keeps the final executed epoch, including its optimizer state. Choose the criterion and any detection threshold using Dev only, before final Test evaluation.

The two Joint implementations have different original dropout defaults (Share 0.5, w/o Share 0.2). For a controlled parameter-sharing ablation, pass the **same** dropout, initialization, data, seed and other hyperparameters to both, e.g. `--dropout 0.5`. Attention's existing dropout is on a projected attention output unused by its original forward; changing that module alone does not create the report's claimed LSTM dropout.

## Train SVM independently

Original report-style RBF fitting, with no artificial epochs:

```bash
.venv/bin/python -m absa.cli.train_svm \
  --train experiments/splits/derived_seed42/train.csv \
  --dev experiments/splits/derived_seed42/dev.csv \
  --output experiments/runs/svm_seed42 --seed 42 --jobs 4
```

This fits CountVectorizer on Train only, then 20 independent SVC outputs with C=10, gamma=0.01, RBF. It retains the source's separate ACD and SC classifiers, including the SC absence class. It saves fitted estimators, vectorizer, labels, split hashes, parameters, Dev metrics and real fit-stage `fit_log.csv`/`fit_log.json`. No neural loss/epoch curves are invented for SVM.

Add `--probability` only if probability estimation is required; libsvm's Train-only internal calibration adds substantial fitting cost. This is separate from the original report configuration. The existing serving probability model is preserved and is not replaced by this command.

`--test` is no longer automatic in the trainer. Legacy explicit trainer Test access requires `--final-test` and rejects overlap; use the final evaluator below for clearly recorded overlap-free subsets.

## Evaluate newly trained checkpoints

Development evaluation can be rerun independently:

```bash
.venv/bin/python -m absa.cli.evaluate_trained \
  --run experiments/runs/lstm_raw_seed42 \
  --data experiments/splits/derived_seed42/dev.csv --split dev \
  --output experiments/runs/lstm_raw_seed42/dev_evaluation.json --device cpu
```

After freezing all absa/training/Dev choices, evaluate each selected neural checkpoint:

```bash
for run in lstm_raw_seed42 lstm_attention_seed42 joint_share_seed42 joint_without_share_seed42; do
  .venv/bin/python -m absa.cli.evaluate_trained \
    --run "experiments/runs/$run" --checkpoint best.pt \
    --data data/datasets/UIT-ViSFD/Test.csv --split test --final-test \
    --exclude-overlap --output "experiments/runs/$run/final_test.json" --device cpu
done
```

SVM final evaluation:

```bash
.venv/bin/python -m absa.cli.evaluate_trained \
  --svm-dir experiments/runs/svm_seed42 \
  --data data/datasets/UIT-ViSFD/Test.csv --split test --final-test \
  --exclude-overlap --output experiments/runs/svm_seed42/final_test.json
```

Because the source splits contain duplicated texts, these commands explicitly request a **filtered copy** at final evaluation. Output records the source hash/count, excluded zero-based source row positions, actual evaluated sample count and `evaluation_kind=filtered_overlap_free_subset`. Original Test.csv stays unchanged. These filtered results are not the same experiment as scoring the full original Test set. Omit `--exclude-overlap` to enforce strict failure instead; use a verified clean official Test split if available.

`--final-test` is mandatory to open Test through the new evaluator. Training/reference data hashes are checked; if a run moves, `--train-reference`/`--dev-reference` must point to identical files. New neural checkpoints include tokenizer snapshots and checksums. `best.pt` is the default; `--checkpoint last.pt` evaluates the last epoch explicitly. Existing output JSON files are not silently overwritten.

The legacy `absa/cli/evaluate.py` remains for serving-checkpoint diagnostics and historical comparisons. Use `absa/cli/evaluate_trained.py` for these new experiment runs and leakage guards.

## Live progress, logs and checkpoint contents

Console shows epoch, batch progress, current total/ACD/SC loss and, after Dev, validation loss, ACD F1, SC F1, epoch duration and best criterion. Epoch timing covers Train/Dev computation and metrics; checkpoint-write I/O is separate. Run outputs include:

```text
config.json          # seeds, hyperparameters, device, mappings, input/code/tokenizer hashes
batches.csv          # real Train/Dev batch losses and elapsed times
history.csv/json     # real epoch losses, Dev metrics, durations
best.json            # selected epoch, metric and value
best.pt              # selected model state, explicit epoch/config/Dev metrics
last.pt              # last state plus Adam optimizer state
status.json          # completion/failure, actual/requested epochs, early_stopped, patience, Test flag
tokenizer/           # exact tokenizer snapshot
```

Optional `--save-every N` adds `epoch_NNNN.pt`. Old serving checkpoints and app selections remain unchanged. The new trainer does not implicitly resume or fine-tune a serving checkpoint. `last.pt` preserves optimizer state for future resume tooling; automatic resume is not part of this implementation.

Progress labels use **ACD per-aspect positive macro F1** and **SC end-to-end three-polarity macro F1**. Full Dev metrics also separately include the legacy flattened ACD/SC-with-absence convention and SC on gold-present positions. These are not interchangeable with the report's unverified metric convention. Actual reported paper scores remain untouched.

## Plot learning and convergence curves

```bash
.venv/bin/python -m absa.cli.plot_training \
  --runs experiments/runs/lstm_raw_seed42 \
         experiments/runs/lstm_attention_seed42 \
         experiments/runs/joint_share_seed42 \
         experiments/runs/joint_without_share_seed42 \
  --output experiments/reports/curves
```

Exports PNG and SVG for Train/Dev loss, Dev ACD F1, Dev SC F1 and cross-model convergence. Curves use actual CSV rows, without smoothing or fabricated extra epochs. Only compare runs with matched data and methodology. Repeat neural runs with different seeds and separate directories to assess variability; SVM fitting logs remain a separate kind of experiment.

## Devices and reproducibility

- `--device cpu`: tested; deterministic same-seed runs produced identical losses and selected weights on this installation.
- `--device auto`: prefers CUDA, then MPS, then CPU. A real backward probe runs before any optimizer update. If auto-selected MPS cannot execute the requested deterministic backward, the trainer prints and records an explicit CPU fallback.
- `--device mps --allow-nondeterministic`: **tested on native Apple Silicon Metal** for all four models. Needed here because an MPS backward operation lacks a deterministic implementation. Seeds/configs are recorded, but bitwise deterministic MPS results are not promised.
- `--device cuda`: implemented with availability checks; CUDA hardware was unavailable for a real CUDA smoke test.

Do not compare backend results as bitwise-identical by assumption. Device probe failures are reported; explicit unavailable/unsupported device requests do not silently change backend. [PyTorch MPS documentation](https://docs.pytorch.org/docs/2.15/notes/mps.html).

## What was actually run

- CPU smoke: **32 real Train / 16 disjoint derived Dev reviews, two epochs, four models**, with reduced embedding width 16 and Attention hidden width 8. Saved under `experiments/smoke_cpu/`.
- Native `auto` strict-determinism probe: reported MPS backward incompatibility and completed on CPU, saved under `experiments/smoke_native/`.
- Explicit nondeterministic MPS smoke: same bounded two-epoch runs, actual `mps` device, under `experiments/smoke_mps/`.
- SVM smoke: **400 Train / 16 Dev reviews**, no probabilities, with actual fit and Dev metrics, in each smoke bundle. No artificial epochs.
- Checkpoint reload and Dev evaluation; actual curve generation and visual inspection.
- **101 automated tests passed** at final validation, including gradient/optimizer updates, missing-aspect loss, exact CPU repeatability, best selection, checkpoint evaluation, final-Test guards, overlap filtering, immutable original data and existing application regression checks.
- No newly trained smoke model was evaluated on the original Test. Test was read only for dataset availability/overlap audit. Old evaluation JSONs are historical outputs, not rerun claims.

These tiny smoke metrics are **not** model-quality estimates or reproduced report results.

## Resources and estimated cost before a full run

The bounded CPU resource probe used default model widths, batch size **8**, sequence length **128**, one warm-up and **3 measured optimizer steps per model**, on arm64 PyTorch 2.15.0 with one CPU thread. It saved no trained benchmark checkpoint. Extrapolating to about **6,813 derived Train rows and 20 epochs**:

| Model | Measured seconds / training step | Estimated training-only time / 20 epochs | Approx. best+last checkpoint storage |
| --- | ---: | ---: | ---: |
| LSTM Raw | 0.0356 | 10.1 min | 150 MiB |
| LSTM + Attention | 0.0418 | 11.9 min | 299 MiB |
| Joint Model Share | 0.0535 | 15.2 min | 158 MiB |
| Joint Model w/o Share | 0.0524 | 14.9 min | 159 MiB |

These are **estimates, not observed full-run times**. Add preprocessing, Dev passes, checkpoint I/O, warm-up and thermal/other workload effects. A different batch size, device, frozen embeddings or dataset changes the cost. The parameter/gradient/Adam memory component is roughly 150–299 MiB; actual RAM also needs activations, tokenizer/PyVi, framework and data buffers. Reserve several GB of free RAM and around 2 GB free disk for four runs and working artifacts; per-epoch snapshots add substantial storage.

The previous full serving SVM probability fit took about **488 seconds** on 7,786 Train reviews (historical metadata, not repeated here); SVM RBF costs are nonlinear in data size and calibration adds overhead. Do not estimate its full fit from the 400-row smoke by simple linear scaling.

Re-measure a bounded probe if needed:

```bash
.venv/bin/python -m absa.cli.benchmark_training \
  --train experiments/smoke_cpu/data/neural_train.csv \
  --device cpu --batch-size 8 --steps 3 \
  --output experiments/resource_estimate_cpu_new.json
```

**No expensive full-scale training was launched in this task.** Remaining prerequisites for an exact historical reproduction are the original Dev split, original FastText initialization/alignment and complete original training configuration/provenance. The new pipelines make fresh, explicitly configured experiments possible without inventing those missing facts.
