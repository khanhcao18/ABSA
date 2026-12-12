# Experiment 2: Impact of Aspect Complexity on Model Performance

Run from the repository root. This experiment evaluates the **same seven trained models
and frozen common Test used in the latest Experiment 1 comparison**. It re-scores the
existing per-review predictions; it never loads a new base model, retrains, preprocesses
reviews differently, tunes a threshold, or writes into Experiment 1.

## Run

```bash
cd /Users/khanhcao/github/ABSA
.venv/bin/python -m experiments.exp02_aspect_complexity.run
```

The default creates a fresh UTC timestamped directory:
`experiments/exp02_aspect_complexity/results/run_<timestamp>/`.
The command prints its absolute path. To choose a predictable name:

```bash
.venv/bin/python -m experiments.exp02_aspect_complexity.run \
  --output experiments/exp02_aspect_complexity/results/my_run_01
```

Use a new name for each run; existing outputs cannot be overwritten. Outputs outside
Experiment 2's `results/` directory are rejected. CPU-only; no GPU, HF token, network,
Colab or additional model download is required. Uses the existing `.venv` packages:
NumPy, pandas, scikit-learn and matplotlib. A fresh clone must first obtain the exact
Experiment 1 artifacts listed in `models.json`; the experiment deliberately fails if
any input is missing or changed instead of silently selecting another checkpoint.

## Frozen sources

`models.json` fixes each checkpoint, decision rule, metric file and prediction archive,
with SHA-256 hashes. `checkpoint_inspection.json` records a read-only inspection of the
existing neural tensor states; both Transformer checkpoint epochs, thresholds, tokenizer
hashes and preprocessing signatures were checked against their saved run configurations.
The manifest also freezes the input CSV, identity manifest, tokenizer snapshots,
run metadata, encoder configuration and existing metric/preprocessing source files.

| Model | Experiment 1 source | Decision rule |
| --- | --- | --- |
| SVM | `evaluations/legacy_check_01/svm_predictions.npz`, `artifacts/svm/` | Original `SVC.predict`, no threshold tuning |
| LSTM Raw | `evaluations/legacy_check_01/lstm_raw_predictions.npz`, `CAE_checkpoint50.pth` | 0.40 |
| LSTM + Attention | `evaluations/legacy_check_01/lstm_attention_predictions.npz`, `ATAE_checkpoint20.pth` | 0.25 |
| Joint Model Share | `evaluations/legacy_check_01/joint_model_share_predictions.npz`, `CAE_checkpoint41.pth` | 0.40 |
| Joint Model w/o Share | `evaluations/legacy_check_01/joint_model_w_o_share_predictions.npz`, `CAE_woshare_checkpoint20.pth` | 0.25 |
| PhoBERT | `evaluations/comparison_phobert_local_lr2e5_v1_test/`, `phobert_local_lr2e5_v1/best.pt` | Saved Dev threshold 0.4258776867389679, epoch 5 |
| BAmBERT | `experiments/exp01b_sota/metrics/bamibert_local_lr2e5_v1_test/`, `bamibert_local_lr2e5_v1/best.pt` | Saved Dev threshold 0.5, epoch 5 |

The alternate random-embedding training runs in `experiments/exp01_main`, zero-shot
heuristics, smoke checkpoints and `artifacts/svm-probability` are not substituted for
the models in the latest comparison. Checkpoint filename numbers on preserved models
are not treated as verified epoch counters.

Scoring slices the exact saved decisions for each gold-defined group. For these models,
this is equivalent to running inference on those same reviews with the same preprocessing
and thresholds, and avoids changes from inference environment differences. It also retains
original SVM boundary decisions and raw sentiment decisions for ACD misses. Before scoring,
the code checks dataset/checkpoint hashes, sample identities, gold-label alignment, stored
numeric threshold decisions, Transformer best epoch/Dev threshold and tokenizer hashes.
It must reproduce **all three overall Experiment 1 metrics for every model**, tolerance
1e-12 on the fraction scale. All frozen source files are re-hashed after export.

## Population and metrics

Raw UIT-ViSFD Test has 2,224 reviews. The exact Experiment 1 common Test,
`experiments/exp01_main/clean_test.csv`, contains 2,217 after its original 7 exclusions.
Experiment 2 preserves those exclusions and raw-source row identities.

- **A**: exactly one distinct supported gold aspect.
- **B**: at least two distinct supported gold aspects, all with the same sentiment.
- **C**: at least two distinct supported gold aspects, with at least two sentiments.

Neutral is a sentiment; absence (`-1`) is not. `OTHERS` is not a supported aspect.
Reviews with no supported aspect cannot belong to A/B/C and are exported separately.
Repeated identical labels count once; contradictory labels fail validation.

Metrics reuse `experiment01.metrics.measure` without changes:

- **ACD Micro F1**: pooled aspect-detection F1 over reviews and supported aspects.
- **SC Gold F1**: macro F1 over the three fixed sentiment classes `[Positive, Negative,
  Neutral]`, on gold-present aspects using **raw, unmasked sentiment predictions**.
  Same fixed labels and `zero_division=0` as Experiment 1.
- **PAIR Micro F1**: pooled F1 requiring both correct detection and sentiment. A detected
  SVM aspect with unresolved sentiment (`-1`) is an incorrect predicted pair.

CSV metric columns ending `_pct` use 0–100. Drop columns `_drop_pp` are signed
`F1(A) - F1(C)` in **percentage points**; negative means C performs better. The CSV also
exports signed relative drops `(A-C)/A × 100`. Missing groups have blank/NA scores;
relative drop is NA if A=0. Overall scores are recomputed on the full common Test,
including no-aspect reviews, and are not an average of group scores.

## Outputs

All files are inside the new run directory:

| File | Contents |
| --- | --- |
| `REPORT.md` | Measured counts, all group metrics, drops, protocol and limitations |
| `group_counts.csv` | Review counts, population proportions, sentiment-pair support |
| `group_assignments.csv` | Every common-Test review's group, gold labels and raw row ID |
| `groups/group_A.csv`, `group_B.csv`, `group_C.csv` | Derived group CSVs with original review fields |
| `excluded_samples.csv` | Common-Test reviews without a supported gold aspect |
| `previously_excluded_from_exp1.csv` | Original raw Test exclusions, with original reasons |
| `group_metrics.csv` | Seven models × three groups, three required F1 scores and pair counts |
| `performance_drop_A_to_C.csv` | A and C scores, signed drops in points and relative percent |
| `overall_metrics.csv` | Overall reproduction of Experiment 1 |
| `gold_support_by_aspect.csv` | Gold aspect/sentiment support for interpreting strata |
| `models.csv` | Checkpoints, archived predictions, decision rules, provenance caveats |
| `source_manifest.json`, `protocol.json` | Frozen sources, hashes, metric definitions and environment |
| `validation.json` | Completion marker, exact overall-metric checks and unchanged source hashes |
| `charts/` | Distribution, ACD, SC Gold, PAIR and A-to-C drop charts in 300 dpi PNG and editable SVG |

A run is complete only when `validation.json` reports `status: complete`. The generated
charts use a white background, serif type, consistent group colors and explicit F1/point
scales suitable for an academic report. They preserve signed drops and provenance notes.

## Limitations

The original-source SVM has known Train/Test contamination; original neural checkpoint
training membership is unverified. These are diagnostic comparisons, not evidence of a
clean independent benchmark. Group sizes, sentiment balance and aspect frequencies differ;
results describe associations with complexity and do not isolate a causal effect. No
statistical significance claim or multi-seed estimate is made. See the exported support
counts before interpreting SC macro F1.

## Verification

```bash
cd /Users/khanhcao/github/ABSA
.venv/bin/python -m pytest experiments/exp02_aspect_complexity/tests -q
.venv/bin/ruff check --no-cache experiments/exp02_aspect_complexity
```

The unit fixtures are synthetic and never used for the experimental results. They cover
gold-only grouping, OTHERS/absence/Neutral, duplicate/conflicting labels, raw SC Gold,
unresolved pairs, signed drops, empty groups, input/identity/threshold corruption,
no overwrites, symlink escape protection, CSV exports and unchanged frozen inputs.
