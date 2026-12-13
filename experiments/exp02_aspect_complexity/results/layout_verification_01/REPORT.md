# Experiment 2: Impact of Aspect Complexity on Model Performance

## Population and protocol

The same frozen 2,217-review UIT-ViSFD common Test used in the latest seven-model Experiment 1 comparison (5 preserved serving models + fine-tuned PhoBERT and BAmBERT local_lr2e5_v1 best.pt). Raw Test has 2,224 rows; the 7 prior exclusions are retained unchanged. Alternate random-embedding baseline training runs, zero-shot heuristics, smoke runs and the probability-retrained SVM are not substituted.

Raw Test: 2,224 reviews. The frozen Experiment 1 common Test has
2,217 reviews; 7 reviews were
already excluded by Experiment 1. Of the common Test, 37 have
no supported gold aspect (including OTHERS-only) and are reported separately.
The three disjoint groups contain 2,180 reviews in total.
Grouping uses distinct supported gold aspects and their gold sentiments, never predictions.

Every score is re-computed from the exact archived Experiment 1 per-review predictions.
This preserves each model's original preprocessing, checkpoint and decision rule. No inference,
training, sampling or threshold search is performed. All seven overall scores are reproduced
before stratification, with absolute tolerance 1e-12 on the 0..1 scale. Hashes, gold labels,
row positions, available sample IDs and saved numeric threshold decisions are validated.
Legacy predictions have no sample IDs; their identity is established using the frozen CSV hash,
full gold arrays, ordered common-Test row positions, and the retained raw-row identity manifest.

| Group | Definition | Reviews | % of common Test | Positive pairs | Negative pairs | Neutral pairs |
| --- | --- | --- | --- | --- | --- | --- |
| A | Single aspect | 290 | 13.08 | 64 | 209 | 17 |
| B | Multiple aspects, same sentiment | 907 | 40.91 | 1730 | 1080 | 14 |
| C | Multiple aspects, different sentiments | 983 | 44.34 | 1883 | 914 | 784 |
| excluded | No supported gold aspect | 37 | 1.67 | 0 | 0 | 0 |

## Metrics by group

Scores below are percentages (0–100). ACD and PAIR are pooled micro F1, not the mean of
per-aspect or per-review F1. SC Gold is macro F1 over Positive, Negative and Neutral on gold
aspects using the **raw sentiment decisions before ACD masking**, with fixed labels [0,1,2]
and zero_division=0, exactly as in Experiment 1. Unresolved SVM sentiments (-1) are not Neutral.
Empty groups have N/A metrics. Per-aspect and per-sentiment support is exported for interpretation.
The overall scores include the no-aspect reviews to reproduce Experiment 1; they are not an
average of the group F1 values.

| Model | Group | n | ACD Micro F1 | SC Gold F1 | PAIR Micro F1 |
| --- | --- | --- | --- | --- | --- |
| SVM | A | 290 | 87.62 | 93.54 | 85.34 |
| SVM | B | 907 | 95.10 | 84.48 | 92.40 |
| SVM | C | 983 | 96.47 | 91.81 | 89.99 |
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

## A-to-C performance drop

Drop = F1(A) − F1(C), in **percentage points**. Negative values mean improved performance in C.
The CSV also reports signed relative drops, (A−C)/A × 100; relative drop is N/A when A=0.

| Model | ACD drop (pp) | SC Gold drop (pp) | PAIR drop (pp) |
| --- | --- | --- | --- |
| SVM | -8.84 | 1.73 | -4.65 |
| LSTM Raw | -16.52 | -3.46 | -4.59 |
| LSTM + Attention | -21.10 | -2.61 | -6.75 |
| Joint Model Share | -17.91 | -9.24 | -5.08 |
| Joint Model w/o Share | -21.09 | -2.09 | -7.60 |
| PhoBERT | -12.95 | -8.45 | -2.57 |
| BAmBERT | -14.91 | -8.80 | -6.66 |

## Interpretation limits

The original-source SVM has known Train/Test contamination; its results are diagnostic and cannot establish independent generalisation. Filtering the Test set does not remove contamination already present in its training history.

Original neural checkpoint training membership is unverified; these preserved-model results cannot be claimed as a clean independent benchmark.

Aspect-complexity groups differ in aspect and sentiment support, review characteristics and size. Differences are descriptive associations, not isolated causal effects of complexity. No significance claim is made; this evaluates one saved checkpoint per model.

SC Gold uses fixed three-class macro F1. Missing or rare sentiment classes in a group affect its value; consult gold_support_by_aspect.csv and group_counts.csv.

## Artifacts and reproducibility

- `group_counts.csv`, `group_assignments.csv`, `groups/group_A.csv` through `group_C.csv`.
- `excluded_samples.csv`: common-Test reviews without a supported aspect.
- `previously_excluded_from_exp1.csv`: original Test rows already omitted by Experiment 1.
- `group_metrics.csv`, `overall_metrics.csv`, `gold_support_by_aspect.csv`.
- `performance_drop_A_to_C.csv`: signed absolute and relative drops.
- `models.csv`, `source_manifest.json`, `protocol.json`, `validation.json`.
- `charts/`: 300 dpi PNG and editable SVG for the distribution, three metrics, and drops.

`validation.json` is written only after scoring, chart generation, and the final source-integrity
check succeed. Its absence means an incomplete run. Experiment 1 inputs are read-only.
See `../../README.md` for the terminal command from the repository root.
