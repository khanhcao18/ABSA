# Experiment 2: separate comparison with the existing Train-only SVM

Only the SVM is replaced in this comparison. No model was retrained, no threshold was
tuned, and the original Experiment 1 and Experiment 2 results remain unchanged.

## Population and inference

The same 2,217 frozen Test reviews are used. The same 37 reviews without a supported gold aspect remain outside A/B/C but contribute to overall scores, exactly as before. The seven original
raw-Test exclusions are preserved. Raw sample IDs, order, gold labels and groups match
the original Experiment 2 run.

| Group | Definition | Reviews |
| --- | --- | --- |
| A | Single aspect | 290 |
| B | Multiple aspects, same sentiment | 907 |
| C | Multiple aspects, different sentiments | 983 |

The SVM is loaded from `artifacts/svm-probability`: the saved BoW vectorizer and
20 fitted RBF SVCs, C=10 and gamma=0.01, with Train-only probability calibration.
Both ACD and SC use **SVC.predict**, including unresolved SC=-1. Probability argmax
and a probability threshold of 0.5 are never substituted. SC Gold uses the raw
sentiment predictions before ACD masking. Original SVM labels are remapped to the
canonical Positive=0, Negative=1, Neutral=2; absent/unresolved=-1.

The bundle hashes and recorded Train/Test hashes are checked. The entire current
common Test is checked for overlap with the recorded Train under normalized text
and the original SVM preprocessing; both checks passed with zero overlaps.

The other six models reuse exactly their archived predictions and thresholds. All
seven original-model overall metrics and all original group metrics were reproduced
before the SVM replacement.

## Overall revised comparison

All scores are percentages (0–100).

| Model | Group | Reviews | ACD Micro F1 | SC Gold F1 | PAIR Micro F1 |
| --- | --- | --- | --- | --- | --- |
| SVM (Train only) | overall | 2217 | 84.48 | 66.34 | 65.67 |
| LSTM Raw | overall | 2217 | 83.54 | 71.85 | 69.04 |
| LSTM + Attention | overall | 2217 | 83.86 | 74.84 | 71.01 |
| Joint Model Share | overall | 2217 | 85.25 | 74.18 | 72.68 |
| Joint Model w/o Share | overall | 2217 | 86.96 | 76.12 | 73.53 |
| PhoBERT | overall | 2217 | 82.42 | 79.12 | 73.62 |
| BAmBERT | overall | 2217 | 84.31 | 80.77 | 75.84 |

## Revised scores by aspect complexity

| Model | Group | Reviews | ACD Micro F1 | SC Gold F1 | PAIR Micro F1 |
| --- | --- | --- | --- | --- | --- |
| SVM (Train only) | A | 290 | 70.92 | 60.91 | 60.53 |
| SVM (Train only) | B | 907 | 84.72 | 58.60 | 74.09 |
| SVM (Train only) | C | 983 | 86.25 | 62.23 | 60.03 |
| LSTM Raw | A | 290 | 69.21 | 62.68 | 59.04 |
| LSTM Raw | B | 907 | 83.29 | 66.17 | 77.78 |
| LSTM Raw | C | 983 | 85.73 | 66.14 | 63.62 |
| LSTM + Attention | A | 290 | 65.62 | 66.62 | 59.32 |
| LSTM + Attention | B | 907 | 83.55 | 67.64 | 79.42 |
| LSTM + Attention | C | 983 | 86.71 | 69.23 | 66.07 |
| Joint Model Share | A | 290 | 69.94 | 59.24 | 62.58 |
| Joint Model Share | B | 907 | 84.48 | 68.40 | 80.99 |
| Joint Model Share | C | 983 | 87.85 | 68.47 | 67.66 |
| Joint Model w/o Share | A | 290 | 68.48 | 68.39 | 60.72 |
| Joint Model w/o Share | B | 907 | 87.02 | 66.57 | 82.49 |
| Joint Model w/o Share | C | 983 | 89.57 | 70.48 | 68.32 |
| PhoBERT | A | 290 | 71.30 | 65.79 | 66.57 |
| PhoBERT | B | 907 | 81.99 | 75.33 | 80.56 |
| PhoBERT | C | 983 | 84.26 | 74.24 | 69.14 |
| BAmBERT | A | 290 | 71.36 | 67.94 | 65.54 |
| BAmBERT | B | 907 | 83.94 | 75.40 | 82.02 |
| BAmBERT | C | 983 | 86.27 | 76.74 | 72.20 |

## Original SVM versus Train-only SVM

The original SVM remains a contaminated diagnostic, not an independent benchmark.

| Model | Group | Reviews | ACD Micro F1 | SC Gold F1 | PAIR Micro F1 |
| --- | --- | --- | --- | --- | --- |
| SVM original (contaminated diagnostic) | overall | 2217 | 95.34 | 92.60 | 90.66 |
| SVM original (contaminated diagnostic) | A | 290 | 87.62 | 93.54 | 85.34 |
| SVM original (contaminated diagnostic) | B | 907 | 95.10 | 84.48 | 92.40 |
| SVM original (contaminated diagnostic) | C | 983 | 96.47 | 91.81 | 89.99 |
| SVM (Train only) | overall | 2217 | 84.48 | 66.34 | 65.67 |
| SVM (Train only) | A | 290 | 70.92 | 60.91 | 60.53 |
| SVM (Train only) | B | 907 | 84.72 | 58.60 | 74.09 |
| SVM (Train only) | C | 983 | 86.25 | 62.23 | 60.03 |

Signed changes below are Train-only minus original, in percentage points. A negative
value means the Train-only variant has a lower score. This comparison changes both
the training procedure and calibration configuration; it does not quantify a causal
effect of leakage alone.

| Group | ACD change (pp) | SC Gold change (pp) | PAIR change (pp) |
| --- | --- | --- | --- |
| overall | -10.86 | -26.26 | -24.99 |
| A | -16.70 | -32.63 | -24.81 |
| B | -10.37 | -25.88 | -18.31 |
| C | -10.22 | -29.58 | -29.96 |

## A-to-C performance drops

Drop = F1(A) − F1(C), in percentage points. Negative means C is higher.

| Model | ACD drop (pp) | SC Gold drop (pp) | PAIR drop (pp) |
| --- | --- | --- | --- |
| SVM (Train only) | -15.33 | -1.33 | 0.50 |
| LSTM Raw | -16.52 | -3.46 | -4.59 |
| LSTM + Attention | -21.10 | -2.61 | -6.75 |
| Joint Model Share | -17.91 | -9.24 | -5.08 |
| Joint Model w/o Share | -21.09 | -2.09 | -7.60 |
| PhoBERT | -12.95 | -8.45 | -2.57 |
| BAmBERT | -14.91 | -8.80 | -6.66 |

## Interpretation limits

The new SVM was fitted on all 7,786 official Train reviews; PhoBERT/BAmBERT use a derived Train/Dev split. The training allocations are different, so this is not a fully controlled retraining benchmark.

Training membership of preserved original neural checkpoints remains unverified. Replacing SVM does not establish independent holdout provenance for those models.

The original/new SVM variants also differ in probability calibration configuration. Their score difference cannot isolate the causal effect of Train/Test leakage alone.

Aspect-complexity groups differ in sentiment and aspect support; signed changes are descriptive, without a causal or statistical significance claim. The common Test has been reused for evaluation; no tuning was performed here.

## Files

`overall_metrics.csv` and `group_metrics.csv` contain the updated seven-model comparison.
`svm_original_vs_train_only.csv` and `svm_change_vs_original.csv` retain the explicit
original/new SVM comparison. `performance_drop_A_to_C.csv` contains signed drops.
`svm_train_only_predictions.npz` contains the actual newly computed predictions.
`charts/` contains dark and academic line figures plus original/new SVM bar charts,
in PNG 300 dpi and editable SVG. `protocol.json`, `source_manifest.json` and
`validation.json` record input hashes, unchanged sources and checks. A run is complete
only when `validation.json` reports `status: complete`.
