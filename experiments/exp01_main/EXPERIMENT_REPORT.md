# Experiment 1A — Unified Vietnamese ABSA benchmark

## Research question and objectives

How do the five existing, independently trained ABSA models compare on identical unseen reviews under a common metric and latency protocol? End-to-end aspect–sentiment pair Micro-F1 is primary. This is a fresh evaluation of local trained runs, not an exact reproduction of the project report.

## Experimental setup

Evaluation: CPU (arm64); one PyTorch/BLAS thread; batch 32; 3 timed full-subset passes after one warmup batch. Python 3.11.18, PyTorch 2.15.0. Timing includes preprocessing, tokenization/vectorization, forward and canonical output conversion; excludes model loading, disk, thresholding and metrics. Timing variability is descriptive SD, not a confidence interval. All models share this protocol; SVM inference n_jobs is set to 1 in memory only.

Neural best.pt artifacts were selected by Dev ACD macro F1 during existing training, not by the new primary metric. These valid checkpoints are reused. All four completed 20 epochs; SVM fitted 20 RBF SVCs. No training was launched here.

## Dataset integrity and leakage audit

Original Train has 7,786 rows; the common derived Train/Dev split has 6,813/973. The original 1,112-review Dev split remains unavailable. Derived split hashes, original source hash, and row provenance match. Train and Dev are disjoint under every model preprocessing transform.

Test source: 2,224 rows. The union of text/processed-input overlaps excludes **7** rows, retaining **2,217 identical reviews for every model**. Text normalization checks NFC/case/whitespace and all three preprocessing variants. Token-ID checks also detect identical padded/truncated inputs (128 tokens) across Train/Dev and Test. No Test labels are used to select exclusions. Original CSVs stay unchanged.

Original Test has 0 duplicate normalized-text rows; the retained subset has 0. Within-Test rows are retained as supplied, not silently deduplicated. IDs use zero-based original Test row position; the original index column is also saved. Retained/excluded CSVs and sample_ids.json provide full provenance.

Thresholds are frozen in thresholds.json before final Test evaluation. Each model uses one global threshold selected on Dev to maximize pair Micro-F1 using the preregistered quantile recipe in protocol.json. No Test tuning or checkpoint selection occurs. Test PR curves are descriptive, not a tuning source.

## Model configurations and hyperparameters

| Model | Best epoch | Dev-selected threshold | Aspect score |
| --- | --- | --- | --- |
| LSTM Raw | 20 | 0.21804868 | uncalibrated_sigmoid |
| LSTM + Attention | 20 | 0.30460575 | uncalibrated_sigmoid |
| Joint Model Share | 16 | 0.37429728 | uncalibrated_sigmoid |
| Joint Model w/o Share | 1 | 0.34815766 | uncalibrated_sigmoid |
| SVM | N/A | 0.19040327 | signed_svc_decision_margin |

Neural models use Adam, LR 0.001, weight decay 0.01, batch 8, gradient clip 5, sentiment loss weight 1, seed 42, length 128, and seeded random trainable embeddings. Training used nondeterministic MPS; evaluation uses CPU. Raw/Joint embedding width is 150; Attention is 300 with hidden size 128. Raw is BiLSTM+mean pooling. Attention is learned-query bilinear attention. Shared Joint dropout is 0.5; nonshared Joint dropout is 0.2; this is not a controlled sharing-only ablation. Model-specific training thresholds also differ. Exact configs, mappings, source/checkpoint hashes and actual effective dropout are saved in model_configs/.

SVM: Train-only CountVectorizer(max_features=10000), twenty independent RBF SVCs, C=10, gamma=0.01, probability=False. ACD signed decision margins support Dev thresholding and PR curves; they are not probabilities. Sentiment probability scores are unavailable and saved as null. Detected aspects with SC head absence remain unresolved; no confidence scores are fabricated. Neural sigmoid/softmax scores are real outputs but are not calibrated confidence guarantees.

## Evaluation metric definitions

All metrics use ten canonical aspects. Sentiments: Positive=0, Negative=1, Neutral=2; absence=-1. OTHERS is outside these ten categories, matching the existing project parser.

- ACD Micro P/R/F1 pools binary aspect decisions across reviews and categories. ACD Macro-F1 averages positive-class F1 over all ten aspects, including zero-support categories with zero_division=0.
- SC Macro-F1 evaluates unmasked sentiment-head decisions on gold-present aspects, averaging the three polarities. SVM unresolved (-1) outputs cause false negatives, never become Neutral. This isolates the SC head from ACD misses.
- End-to-end pair Micro P/R/F1 matches (review ID, aspect, sentiment) exactly. Wrong sentiment causes one FP and one FN. A detected unresolved SVM prediction is a nonmatching predicted pair, hence FP.
- Review Exact Match requires the complete predicted aspect–sentiment set to equal gold; matching empty sets count as correct.
- Per-aspect tables include ACD and pair precision/recall/F1 and gold support. Confusion matrices distinguish absent and unresolved outputs. PR curves/AP summarize ACD ranking only; their points do not alter the frozen operating threshold.

All 110 automated tests passed before final evaluation, including nine new metric/split/threshold tests. Raw benchmark.json values are fractions; comparison tables and figures display percentages.

## Actual experimental results

| Model | ACD micro F1 | ACD macro F1 | SC gold macro F1 | Pair micro F1 | Exact match | ms/review |
| --- | --- | --- | --- | --- | --- | --- |
| LSTM Raw | 58.03 | 44.17 | 67.09 | 44.32 | 0.00 | 0.559 |
| LSTM + Attention | 57.84 | 41.02 | 65.85 | 43.13 | 0.41 | 0.582 |
| Joint Model Share | 57.88 | 38.75 | 60.29 | 46.36 | 0.63 | 1.781 |
| Joint Model w/o Share | 55.47 | 25.96 | 50.59 | 34.10 | 0.36 | 1.719 |
| SVM | 82.25 | 76.87 | 65.64 | 65.77 | 24.81 | 9.372 |

## Main findings and limitations

The highest primary score is **SVM: 65.77% pair Micro-F1**. Next is Joint Model Share at 46.36%. These are newly measured results on the same clean subset, not historical scores.

The primary gap between SVM and the best neural run is 19.41 percentage points. This is a comparison of these recorded runs, not evidence that SVM is universally superior to neural ABSA.

LSTM Raw predicts 13,049 pairs against 6,695 gold pairs, with ACD precision 43.90% and recall 85.57%. Its review Exact Match is 0.00%. Gold-aspect SC is much stronger than end-to-end extraction, highlighting false detections and missed complete label sets.

All four neural runs have zero pair F1 for SCREEN (269 gold examples) and STORAGE (27 gold examples). STORAGE is especially sparse; zero SCREEN performance also warrants investigation on Dev. The nonshared model's selected epoch is 1 despite 20 completed epochs; its later epochs did not improve the original Dev checkpoint-selection criterion. Completion should not be described as successful convergence.

SVM produces 363 detected aspects with an unresolved sentiment head. These are retained as pair false positives, not dropped or converted to Neutral. SVM takes 16.8 times the LSTM Raw per-review CPU time in this measurement; compare using the saved timing scope rather than calling this model-only or GPU latency.

The five runs use one seed and a derived Dev split. No confidence interval or statistical significance claim is made. Full-width models completed training, but completion does not establish convergence or quality. Inspect the real loss/Dev curves, class imbalance, and selected thresholds before attributing performance to model families. Calibration, per-aspect threshold tuning, additional seeds and hyperparameter searches were not performed. CPU timings are workload/environment-specific and should not be interpreted as MPS speed estimates.

## Differences from the original project report

The official Dev and original FastText alignment are missing. The current experiment uses a recorded derived Dev and random embeddings. Existing LSTM Raw source uses mean pooling rather than the slide Conv1D/average+max drawing; Attention does not implement theoretical aspect-embedding concatenation. Shared/nonshared dropout settings differ. Checkpoint selection used Dev ACD macro F1; the new primary is pair Micro-F1. Original report metric definitions/provenance are not fully recoverable. Filtered Test population and new definitions differ, so paper scores are not copied or treated as directly comparable.

## Missing artifacts, failures and preservation

Original Dev, original FastText initialization/alignment, and complete historical run provenance remain missing. Existing local training runs all passed the prior checkpoint/history audit. This experiment does not require experiments/logs/: real history files are inside runs. SVM sentiment probabilities are unavailable by design. No models were retrained, and all protected run/serving artifacts remained byte-identical (integrity.json). Gradio application files were preserved. No commits or pushes were made.

## Recommendations and future baselines

1. Freeze this protocol and keep the Test results as final for this experiment. Use Dev for any future training/threshold choices; report subsequent Test reuse transparently.
2. Repeat neural baselines across multiple seeds, using matched dropout and initialization for a controlled sharing ablation. Recover official Dev and FastText assets if historical reproduction is required.
3. Investigate loss/Dev trajectories and rare-aspect performance. Select future checkpoints using the declared Dev primary metric rather than changing selection after seeing Test results.
4. Add PhoBERT, BamiBERT and CafeBERT through the predictor interface described in experiment01/README.md. No Transformer model is implemented or trained in this task. Reuse frozen IDs, metric definitions and timing conditions; audit any new tokenizer/input collisions and version the common subset if exclusions change.

## Reproduction commands

From the repository root:

```bash
.venv/bin/python -m pytest tests/test_experiment01.py -q
.venv/bin/python -m absa.cli.run_experiment01 --output experiments/exp01_main_reproduction --batch-size 32 --repeats 3
```

The output must be new/empty. Existing experiments and model runs are not overwritten. To regenerate figures/tables from recorded artifacts without inference:

```bash
.venv/bin/python -c "from experiment01.reporting import generate; generate('experiments/exp01_main')"
```

## Artifact locations

- benchmark.csv/json: raw metrics and latency.
- predictions/: actual sample-level JSONL and compressed canonical arrays.
- retained_sample_ids.csv, excluded_sample_ids.csv, sample_ids.json, clean_test.csv: frozen population.
- dataset_audit.json, protocol.json, thresholds.json, model_configs/, integrity.json: methodology and provenance.
- per_aspect/, confusion/, precision_recall/, latency/: machine-readable detailed results.
- figures/: publication PNG (300 dpi) and vector PDF.
- tables/: CSV, Markdown and LaTeX comparisons.
- Source training histories remain unchanged in experiments/runs/.


## Training completion evidence

| Run | Completed training | Selected best epoch |
| --- | --- | --- |
| lstm_raw_seed42 | 20/20 epochs; complete | 20 |
| lstm_attention_seed42 | 20/20 epochs; complete | 20 |
| joint_share_seed42 | 20/20 epochs; complete | 16 |
| joint_without_share_seed42 | 20/20 epochs; complete | 1 |
| svm_seed42 | All 20 SVCs fitted; Dev evaluation logged | N/A |

The checkpoint/history audit additionally verified contiguous epoch and batch records, 17,040 Adam updates per neural model, strict reloads, and tokenizer/dataset integrity. See training_completion_audit.json.
