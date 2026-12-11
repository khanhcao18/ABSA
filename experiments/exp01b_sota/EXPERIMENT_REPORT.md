# Experiment 1B — Controlled Vietnamese Transformer ABSA baselines

## Status and research objective

Compare pretrained Vietnamese encoders under one common ABSA head, Train/Dev split, frozen Test population and primary pair Micro-F1. No expensive full Transformer training was launched. Pending entries are not measured scores. Smoke results are excluded from benchmark rankings.

## Experiment 1A audit

Actual checkpoint, optimizer-step, history, split, artifact-manifest and saved-prediction audit passed: True. All four neural models completed 20 epochs (17,040 Adam steps each); SVM fitted 20 classifiers. Selected epochs: Raw 20, Attention 20, Joint Share 16, Joint w/o Share 1. Existing results and model/application files remain preserved.

Active protocol: derived Train/Dev has 6,813/973 reviews. Official Dev was recovered separately during 1B and is not substituted; recurrent models use random embeddings, FastText assets missing; Joint dropout differs; one seed; historical selection was Dev ACD macro F1 rather than the new primary metric. Prior Test inspection is disclosed.

## Dataset protocol and label consistency

Common version: exp01a-clean-v1; **2,217 retained Test IDs**. Additional exclusions found by audited tokenizers: 0. Audited encoders: phobert, bamibert, cafebert. Original Experiment 1A IDs and datasets are not modified. Preflight checks both processed text and exact truncated input IDs across Train/Dev and Test. Tokenizer/model revision, max length and preprocessing signature must match before final evaluation. If exclusions grow, a new common manifest and re-scored actual 1A predictions are written; mismatched populations are never merged.

Canonical aspect order: BATTERY, CAMERA, DESIGN, FEATURES, GENERAL, PERFORMANCE, PRICE, SCREEN, SER&ACC, STORAGE. Positive=0, Negative=1, Neutral=2; absent=-1. Absence is masked out of sentiment loss and is never Neutral. The original ten-category parser ignores OTHERS.

## Implemented architecture and training

All baselines use full pretrained encoder fine-tuning, attention-mask mean pooling over non-padding tokens including special tokens, dropout 0.1, one ten-logit ACD head and an aspect-specific 30-logit SC head reshaped to [B,10,3]. ACD loss is mean BCEWithLogits; SC is mean CE over gold-present positions, with differentiable zero for an all-absent batch. Total loss is ACD + configurable weight × SC (default 1). This is our controlled baseline, not a replication of the published downstream heads or distillation system.

AdamW, LR 2e-5, weight decay 0.01, warmup 10%, linear decay, clipping 1.0; default microbatch 8 × accumulation 2 = effective 16; length 128; seed 42; maximum five epochs, early stopping patience two. Gradient accumulation handles a final partial group. Checkpoints are selected by Dev threshold-optimized pair Micro-F1. The exact 1A global quantile threshold recipe is reused. Test is not opened by the trainer.

Saved best/last checkpoints contain explicit epoch/config/Dev threshold. Last also preserves AdamW, scheduler, loader-generator and Python/NumPy/Torch/backend RNG states. Resume replays only completed epochs, requires an identical schedule and a NEW directory, and was unit-tested against uninterrupted CPU training. No implicit frozen encoder or LoRA is used.

## Encoder preprocessing, availability and licenses

- PhoBERT-base-v2: official VnCoreNLP wseg/tone-normalization pipeline, cached per content and asset hashes. Negation/punctuation/case retained. Real testing found PyJNIus truncates non-BMP emojis; emoji graphemes are now protected by reversible placeholders around segmentation, with round-trip tests. This documented workaround preserves the original emoji. [Official model card](https://huggingface.co/vinai/phobert-base-v2).
- BamiBERT: raw NFC text, its own fast tokenizer; no PhoBERT segmentation. [Official model card](https://huggingface.co/Qualcomm-AI-Research/BamiBERT).
- CafeBERT: raw NFC, its own SentencePiece/XLM-R tokenizer, verified in the full split audit. Encoder weights were not downloaded. [Official model card](https://huggingface.co/uitnlp/CafeBERT).
- GoiBERT-M: optional compact 49.4M encoder, raw text/Bami-family vocabulary; the paper calls it GoiBERT-large. The HF repository is gated, with a custom community license; no optional weights were downloaded or silently substituted. [Official model card](https://huggingface.co/TwoheartsTechnologies/GoiBERT-M).

Licenses recorded from model cards: PhoBERT AGPL-3.0; BamiBERT BSD-3-Clause-Clear plus Qualcomm Responsible AI License; CafeBERT Apache-2.0; GoiBERT custom Community Model License 1.0. Source revision/card metadata are in configs/. This records source notices, not a legal compatibility opinion. Use the original authors’ citation instructions.

## Actual smoke verification

| Run | Train/Dev | Batch / length | Updates | Reload verified |
| --- | --- | --- | --- | --- |
| bamibert_mps | 4/4 | 1/64 | 2 | True |
| bamibert_mps_batch8 | 32/8 | 8/128 | 2 | True |
| phobert_mps | 4/4 | 1/64 | 2 | True |
| phobert_mps_batch8 | 32/8 | 8/128 | 2 | True |

These are bounded full-encoder tests on real disjoint Train/Dev reviews. Verified pretrained loading, tokenization, canonical labels, output dimensions, finite losses, nonzero encoder gradients, actual encoder-weight updates, accumulation, Dev selection, checkpoint saves/reloads and metric compatibility. All are one epoch; none uses Test or supplies a benchmark-quality estimate. CPU tiny-model tests separately verify exact resume and metric edge cases; they are not described as pretrained smoke tests.

## Hardware and estimated resources

Native machine: Apple Silicon arm64, 16 GiB unified RAM, PyTorch 2.15.0, Python 3.11.18. Real full-width PhoBERT/BamiBERT MPS smoke tests include microbatch 8, length 128 and gradient checkpointing. Float32 is used; CUDA AMP is not enabled on MPS. CPU is tested; CUDA code is available but no NVIDIA GPU was available. Process peak RSS comes from OS ru_maxrss; MPS allocation fields are current samples, not claimed true GPU peaks. Actual counts/times/checkpoint sizes are saved per run.

A full-width smoke checkpoint pair consumes approximately 2.0 GiB for PhoBERT and 1.5 GiB for BamiBERT. Keep several GiB of additional free RAM and at least 8–10 GiB free disk for caches, two runs and recovery copies. Full five-epoch time has not been measured; the tiny warmup-heavy smokes cannot establish a reliable full-run wall-time estimate. Expect substantially longer than the smoke duration (hundreds of batches per epoch); inspect the first full epoch for a local estimate. CafeBERT is ~559M parameters: float32 weights/gradients/two Adam states alone are about 8.3 GiB, before activations and framework/serialization buffers. Local full training is guarded; prefer CUDA with microbatch 1 and accumulation 16.

## Metrics and measured combined results

All metrics reuse experiment01.metrics. Primary is end-to-end pair Micro-F1; SC gold accuracy is additionally calculated on unmasked sentiment-head decisions at gold-present aspects. ACD micro P/R/F1, ten-aspect macro F1, SC gold macro F1, pair P/R/F1, exact match, per-aspect support and confusion outputs are saved. Values in machine-readable files are fractions; display tables use percentages.

Rows tagged 1A are re-scored from their actual saved predictions at the common IDs, not new training or externally reported scores. Transformer rows appear only after full runs and final evaluation; smoke scores remain excluded.

| Model | Status | ACD micro F1 | SC gold macro F1 | Pair micro F1 | SC gold accuracy |
| --- | --- | --- | --- | --- | --- |
| LSTM Raw | measured_1a_predictions | 58.03 | 67.09 | 44.32 | 75.21 |
| LSTM + Attention | measured_1a_predictions | 57.84 | 65.85 | 43.13 | 74.34 |
| Joint Model Share | measured_1a_predictions | 57.88 | 60.29 | 46.36 | 76.58 |
| Joint Model w/o Share | measured_1a_predictions | 55.47 | 50.59 | 34.10 | 61.27 |
| SVM | measured_1a_predictions | 82.25 | 65.64 | 65.77 | 64.50 |
| phobert | pending_full_training_and_final_evaluation | pending | pending | pending | pending |
| bamibert | pending_full_training_and_final_evaluation | pending | pending | pending | pending |
| cafebert | pending_full_training_and_final_evaluation | pending | pending | pending | pending |
| goibert | pending_full_training_and_final_evaluation | pending | pending | pending | pending |

## Efficiency methodology

benchmark_absa_efficiency.py measures all requested models on the same CPU, one thread, batch 32 and three passes after warmup. It separates fresh end-to-end preprocessing/tokenization/forward/score conversion from prepared-input forward time. Reports median and p95 batch latency, amortized ms/review and throughput. These are batch percentiles, not per-review percentile claims. Neural precision is float32; libsvm retains its native float64 arithmetic. Other-device Transformer evaluation times are tagged separately and are not merged with CPU measurements. Literature L40S/8-thread CPU timings are not compared numerically with ours.

## External literature — separate from measured results

| Model | External detection F1 | External pair F1 |
| --- | --- | --- |
| PhoBERT-v2 | 89.32 | 84.05 |
| ViSoBERT | 88.93 | 83.77 |
| BamiBERT | 89.26 | 84.41 |
| GoiBERT-base | 89.30 | 83.94 |
| GoiBERT-large | 89.81 | 84.78 |
| CafeBERT | 90.05 | 85.98 |

Values were checked in the [GoiBERT repository](https://github.com/Nhantran65/GoiBERT#complete-results-all-15-metrics); see the [paper](https://arxiv.org/abs/2610.30067) and [BamiBERT paper](https://arxiv.org/abs/2607.02259). Source metric/data code and paper config were also retrieved and hashed. They confirm official 7786/1112/2224 splits, distinct absence/Neutral labels, 11-slot detection including OTHERS, and pair micro-F1 over ten polarity slots. The source uses first-token dense/tanh, per-slot CE, longer training and, for GoiBERT, distillation/LLRD; our masked-mean BCE+masked-CE heads differ. These external values are not our results and do not support an outperforming-SOTA claim.

## Failures, fixes and remaining limitations

Initial PhoBERT access required HF terminal authentication and model access approval; access was then verified and real pretrained smoke tests completed. Downloads initially stalled; verified HTTP ranges recovered the exact upstream LFS SHA256. No credentials are stored in experiment artifacts. CafeBERT tokenizer exposed a SentencePiece 0.2.3 / Protobuf 6 incompatibility; the tested dependencies pin SentencePiece 0.2.1 with Protobuf <7. Available download/setup logs are preserved under logs/; resolved preflight errors are summarized here, not reconstructed as training logs.

Remaining: no full Transformer training or final Transformer Test score yet; CafeBERT encoder/CUDA hardware not smoke-tested; optional GoiBERT weights/access not tested; original FastText initialization missing; official Dev is recovered but intentionally outside the frozen active protocol; results from one seed and different historical checkpoint criteria require cautious interpretation. No old models were retrained, and no Git commit/push was made. Split checks concern supervised task data; the encoders’ generic pretraining corpora were not independently decontaminated.

## Exact execution and recovery

See README.md for copy-paste commands for every encoder, MPS/CUDA profiles, sequential caffeinate execution, checkpoint recovery, frozen-ID final evaluation and report regeneration. Do not rerun successful full experiments into the same directory. Full training is a manual step.

Recommended next steps: run PhoBERT then BamiBERT using the prepared script; inspect Dev histories and choose all hyperparameters on Dev; evaluate best.pt only after choices are frozen; run identical CPU efficiency measurements when adding Transformer points; then consider CafeBERT on CUDA and multiple matched seeds.


## Rough compute projection (not measured full runs)

For planning only, resource_estimates.json scales the measured batch-8/length-128 smoke Train+Dev epoch by 974 full Train+Dev batches / 5 smoke batches and five epochs. This warmup-heavy linear model does not predict checkpoint I/O, startup, thermal effects or early stopping. It is not a measured training duration.

- phobert: approximately 53.4 minutes of projected Train+Dev computation for five epochs under those assumptions.
- bamibert: approximately 50.0 minutes of projected Train+Dev computation for five epochs under those assumptions.

Use the first actual full epoch to replace this rough projection.


## Recovered official dataset reference — not an active split change

The [official UIT-ViSFD archive](https://github.com/LuongPhan/UIT-ViSFD) was retrieved as a separate reference. It contains Train 7,786, Dev 1,112 and Test 2,224. All three raw hashes match the GoiBERT data checksum manifest. Official Train/Test comments and labels match the active source rows in order, although file-byte hashes differ. Cached files are under cache/official_dataset_reference/; configs/official_dataset_reference.json records provenance.

Experiment 1B still uses the same 6,813/973 derived split and 2,217 common Test IDs as 1A. Switching to the recovered Dev would change training membership/protocol and requires a separate versioned experiment and fair baseline retraining, not an automatic replacement here.
