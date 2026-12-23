# Test scores: five current baselines and selected PhoBERT

All six models use the same augmented training split (16,813 reviews), the same Dev split (973 reviews), and the same frozen, overlap-free Test subset (2,217 reviews). The Test subset retains the pre-existing common sample IDs; input audits found no additional Train/Dev overlaps for these six pipelines. Original Test text and labels are unchanged.

The four neural baselines use the completed augmented_v1_padding_v2_wd0_lr3e4_es5 runs and their saved best.pt checkpoints. SVM uses svm_augmented_v1_padding_v2_seed42, the Train-only reconstructed SVM. PhoBERT uses the imported epoch-7 checkpoint explicitly selected by the user; its original completion status was absent, and this evaluation does not claim that its scheduled training completed.

Operating thresholds are selected on Dev only with the existing fixed quantile search maximizing pair micro F1, then frozen before Test inference. No checkpoint or threshold is selected using Test results. Baseline checkpoints were originally selected by Dev ACD macro F1; PhoBERT's checkpoint was accepted using its recorded Dev results.

Metrics use the canonical functions in absa/experiment01/metrics.py:

- ACD micro F1: aspect detection pooled over all ten aspects.
- SC gold macro F1: sentiment macro F1 on gold-present aspects, before aspect-detection masking.
- Pair micro F1: end-to-end aspect-and-polarity pair F1.

Scores in scores.csv are percentages; benchmark.json uses fractions in [0,1]. Per-model .npz files retain predictions and matching sample IDs for recomputation. Input audits, fixed Dev thresholds, checkpoint identities and protocol hashes are recorded alongside the results.

Inference runs on CPU with one computation thread. This is a score-only evaluation, not a repeated latency benchmark. No figures are generated or modified.
