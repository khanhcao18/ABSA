# Model audit — Vietnamese ABSA

Audit date: **2026-12-10**. Scope: the current `deploy-with-gradio` workspace, the supplied **AIIII.pptx** (42 slides), **Group26_Report (1).pdf** (15 pages), and original source/artifacts found in the sibling `ABSA` checkout. No commit or push was performed.

## Training restoration update — 2026-12-11

Complete independent neural training, split preparation, checkpoint evaluation, live progress, CSV/JSON epoch logs, loss/F1/convergence plots and device controls are now implemented. The SVM trainer is retained with fit-stage logs and stricter split guards. **No full-scale neural experiment was run**; actual CPU and MPS smoke results and the remaining limitations are documented in [docs/TRAINING.md](TRAINING.md).

The four original `.pth` artifacts remain unchanged and contain no epoch metadata; filename numbers cannot verify their original training epoch. Newly trained checkpoints store explicit epochs. The original Dev and FastText initialization/alignment assets remain missing. The old sibling source checkout is no longer available locally; historical parity checks remain as earlier evidence.

The original raw Train/Test files also contain overlapping texts (5 normalized shared texts; 7 with Attention preprocessing). New final evaluation refuses contamination unless explicitly instructed to report an overlap-filtered subset with excluded row positions and actual counts. Source files stay untouched. See `experiments/training_audit.json` for the machine-readable audit. Historical evaluation tables below are preserved as earlier diagnostics, not reclassified as leakage-free benchmarks.

## Current update: SVM with estimated probabilities

At the user's request, the default SVM has been changed to a **new Train-only, probability-enabled variant** in `data/artifacts/svm-probability/`. The original fitted model and vectorizer under `data/artifacts/svm/` remain unchanged and can still be selected through `ABSA_SVM_DIR=./artifacts/svm`.

- Same source methodology: CountVectorizer (maximum 10,000 features), 20 independent RBF SVC outputs, **C=10, gamma=0.01**. The requested change is **probability=True**, with **random_state=42** recorded for reproducibility.
- Fit the vocabulary and all 20 classifiers on the **7,786 Train reviews only**. Test has **2,224 reviews** and is only transformed/evaluated after fitting; it is not concatenated into training or used for calibration/tuning. The original missing Dev split is not invented.
- Libsvm estimates probabilities using internal 5-fold calibration on Train (binary Platt scaling, extended by pairwise coupling for multiclass outputs). This produces **estimated class probabilities**, not a guarantee that each prediction is correct. See the [scikit-learn method documentation](https://scikit-learn.org/1.6/modules/svm.html#scores-and-probabilities).
- Keep `SVC.predict` for aspect/sentiment labels. Its decision can differ from `predict_proba` argmax. `aspect_score` is **P(aspect present)**; `sentiment_score` is **P(the actual predicted sentiment)**, never the probability of a different class. The probability slider remains disabled for SVM because inference still uses the SVC decision boundary.
- Do not renormalize away the original sentiment absence class (-1). Absent aspects retain null sentiment/SC score. If a detected aspect receives SC=-1, retain “Chưa gán nhãn” and no SC confidence. The original independent-output limitation remains explicit.
- `load_svm` validates probability metadata against fitted estimator flags/calibration parameters. Score decoding verifies class order, distribution shape, finiteness, bounds and normalization. Invalid probability outputs produce errors, not invented percentages.
- Single-review results, comparison, batches and CSV/JSON exports use the same fitted probabilities. Exported `score_method=libsvm_platt_cv5` distinguishes these values from neural sigmoid/softmax and from the original SVM's null scores.
- Reproduction command: `.venv/bin/python -m absa.cli.train_svm --probability --seed 42 --output data/artifacts/svm-probability-new`. Never overwrite the original bundle; the trainer refuses nonempty output directories.
- Training parameters, split hashes, artifact hashes and newly measured Test F1 are saved in the new bundle's `metadata.json`. Current all-model metrics are in `experiments/evaluations/checkpoint_evaluation.json`; probability quality (Brier/log loss with explicit definitions) is in `experiments/evaluations/svm_probability_evaluation.json`. These are separate from the **reported experimental results**, which remain unchanged.
- The previous original-SVM diagnostics are preserved in `experiments/evaluations/checkpoint_evaluation_original_svm.json`. The leakage warning below refers to that original model; it is not a claim that the newly trained variant uses Test for fitting.

### Measured outcome of the probability update

The full training run completed successfully (487.749 seconds for fitting). On the separate **2,224-review Test** split, the newly trained SVM produced:

| Metric | Measured value |
| --- | ---: |
| ACD flat macro F1 (%) | 89.0767 |
| SC flat macro F1 including absence (%) | 70.1016 |
| SC macro F1 on gold-present aspects (%) | 65.2689 |
| Mean binary ACD Brier score | 0.067487 |
| Mean log loss across 20 outputs (SC includes absence) | 0.308857 |

These are new measurements for the probability-enabled Train-only model, not the report's original SVM results. Brier/log loss are recorded as diagnostics; no claim of perfect calibration is made. Lower loss is better, but no improvement claim is made without a comparable baseline.

Current classifier SHA-256: `a4c1cdb5fed4ce45cdbb65966fd7e4bf4b1f510b2b182ad6877b96e201763ffb`; vectorizer SHA-256: `e6344475105fd69c381dd53523b9f385b69c242fc6ef237223d1a3086f61f7c3`. Checks confirmed both original SVM artifacts remain unchanged.

**86 automated tests passed**, including direct equality of displayed scores with the fitted model's class probabilities, preserved SVC decisions, legacy original-model support, invalid/NaN distributions, CSV exports and model comparison. The trainer also supports `--jobs 4` for future runs while keeping the same data, parameters and seed.

## Baseline audit before the probability update

The following sections document the recovered original artifacts and the earlier integration. References to the original SVM as the serving default and to its missing probabilities describe that earlier baseline; the current default is the probability-enabled model described above.

## Outcome and boundaries

All five named configurations now perform real inference independently: **SVM, LSTM Raw, LSTM + Attention, Joint Model Share, Joint Model w/o Share**. The original four neural checkpoints remain byte-for-byte unchanged. The original SVM and fitted vectorizer were recovered and copied without retraining.

**This is an operational integration of the available original implementations, not a verified reproduction of every architecture drawing or reported experiment.** In particular:

1. Slide 24 shows Conv1D, SpatialDropout1D, global average and max pooling after BiLSTM. The original LSTM absa/training/inference code and checkpoint have **no Conv1D**, use post-LSTM dropout and **temporal mean pooling only**. The app explicitly describes the original-source baseline under the report's `LSTM Raw` name. A model matching the entire drawing needs an agreed specification and new trained weights; renaming or inserting untrained layers cannot resolve this.
2. The report's §3.3 discusses aspect embeddings concatenated to token inputs (ATAE). The supplied Attention absa/training/inference code instead uses one learned bilinear query shared over the sequence, with no concatenated aspect embedding. The supplied checkpoint supports that implementation. The app exposes the discrepancy rather than calling it a verified implementation of theoretical ATAE.
3. The original SVM preprocessing fits BoW after concatenating Train and Test; its training script then splits the combined matrix randomly without a saved seed or row IDs. The original SVM's Test results cannot be advertised as independent holdout performance.
4. The original Dev split (1,112 reviews) and complete neural training provenance are missing. Current checkpoint scores differ from the report and are displayed separately.

These are source-material/provenance limitations. They remain visible in the application, this file, and README; no simulated models, copied predictions, invented probabilities, guessed Dev split or made-up evaluation is used.

## Sources and inspection

- **AIIII.pptx**: methods list on slide 15, LSTM architecture image on slide 24 (image inspected directly), Attention on slides 25–28, Joint architecture images and attention descriptions on slides 29–36, metric description on slide 38, five-model result table on slide 39.
- **Group26_Report (1).pdf**: §3 methodology, §4.1 dataset/preprocessing (pp. 11–12), §4.2 evaluation (pp. 12–13), §4.3 implementation parameters and §4.4 Table 3 (p. 13). Page 13 was rendered and visually checked, including the table and SVM parameters. The editable report under `ABSA/report/` was cross-checked against the supplied PDF; the PDF is authoritative.
- Original code: `ABSA/Model/ML.py`, `Model/LSTM.py`, `Model/LSTM_attention.py`, `Model/JointModel.py`, `Data/preprocess_for_ML.py`, `Data/preprocess_for_LSTM.py`, `Data/preprocess_for_CAE.py`, `Data/preprocess_for_input_infer.py`, and `UI/infer_*.py`.
- Current project: every Python source module, README, tools/requirements/configuration, CSS, tests, all four `.pth` files, tokenizer cache, tracked-file inventory and hidden runtime directories. `.venv` contains installed libraries, `.git` history; they are not additional datasets or trained model configurations.
- Original model files and raw Train/Test were found locally; no external replacement dataset or model was downloaded. Runtime installation added Plotly and pinned sklearn to the original artifact version.

`experiments/evaluations/source_manifest.json` records the exact academic-source and neural-checkpoint SHA-256 identities. `data/artifacts/svm/metadata.json` records recovered SVM/vectorizer hashes and source-script identities. `data/datasets/UIT-ViSFD/provenance.json` records raw split identities. Local source paths in these manifests are audit evidence, not runtime dependencies.

## Before / after discrepancies

| Original application issue | Resolution / remaining limit |
| --- | --- |
| Only four neural options, inconsistent names | Registry now contains the five exact names; old Python IDs remain aliases |
| `absa/models/svm.py` only raised NotImplementedError | Integrated original fitted SVM and vectorizer, checked shapes, classes, version and SHA-256 |
| sklearn 1.9.1 could not run pickled 1.6.0 SVC (`_effective_probability` missing) | Pinned **scikit-learn 1.6.0**; verified actual predictions |
| All neural models used one modified preprocessing transform | Separate source-based transforms for Attention, baseline/Joint and SVM |
| Generic label conversion could conflate sentiment orders | Preserve each model's actual order and decode to canonical aspect/sentiment names |
| Non-detected aspects retained a spurious sentiment in JSON | Return `detected=false`, `sentiment=null`, `sentiment_score=null` |
| Four-model comparison lacked sentiment score/time | Five independent pipelines, both scores where provided, per-review/model elapsed time, partial-failure retention |
| No CSV workflow, distributions or exports | Added bounded CSV batch comparison, distributions grouped by model and aspect, session-specific CSV/JSON exports |
| No published performance page | Added exact reported table and grouped bar chart, architecture notes, Share vs w/o Share, best reported model and separate measured-checkpoint section |
| No explicit architecture/provenance limitations | Documented and surfaced the LSTM diagram/Attention theory mismatch, missing Dev and original SVM leakage |

## Model-by-model verification

### SVM

Artifacts: `data/artifacts/svm/ML_Model`, `vectorizer_for_ML`, `metadata.json`.

- Actual estimator: sklearn `MultiOutputClassifier`, **20 fitted SVC estimators**. Each has `C=10`, `gamma=0.01`, `kernel='rbf'`, `probability=False`.
- Fitted transform: `CountVectorizer(max_features=10000)`, with exactly **10,000 vocabulary entries**; classifier `n_features_in_=10000`.
- First ten outputs are independent binary ACD decisions; next ten are SC classes, including `-1` for missing. This follows the recovered training code; it is not silently replaced with ten conditional sentiment models or TF-IDF.
- Original aspect order: BATTERY, CAMERA, DESIGN, FEATURES, GENERAL, PERFORMANCE, PRICE, SCREEN, SER&ACC, STORAGE.
- Original SC mapping: **Neutral=0, Negative=1, Positive=2**, missing=-1.
- Runtime uses its own preprocessing and fitted vectorizer. It never calls the BKAI tokenizer or a neural model. No fitting happens during inference.
- Source training preprocessing: lowercase → delete ASCII punctuation → remove digits → PyVi → remove emoji; NFC is applied first for canonically equivalent Unicode input. Preserves underscore token boundaries used when fitting BoW.
- The old SVM UI path applied extra punctuation deletion after word segmentation, destroying underscores and omitting digit removal. Integration follows the **training transform**, documenting this correction.
- No probability scores exist. `aspect_score` and `sentiment_score` are `null`, and the threshold slider is disabled. Raw margins are not labelled probabilities.
- ACD and SC estimators are independent; if ACD=1 but SC=-1, the result is “Chưa gán nhãn” with a warning. This is not neutral, not a fabricated sentiment and not a substitution from another model.
- Pickles are only loaded from the configured local model directory, with required metadata/checksums. User-uploaded CSV files never become model artifacts.

### LSTM Raw

Artifact: `CAE_checkpoint50.pth`. Filename alone does not identify the architecture.

- Actual embedding: **(64,001, 150)**.
- Actual recurrent layer: **one-layer BiLSTM, hidden size 75 per direction**; reverse-direction tensors are present in the checkpoint.
- Post-LSTM dropout 0.5; temporal mean over the entire padded 128-token sequence; ten ACD MLPs (150→32→1) and ten independent SC MLPs (150→32→3).
- No attention, Conv1D, max-pooling branch or SpatialDropout1D.
- The checkpoint loads with `strict=True` into both the current definition and the **original training `Model/LSTM.py::LSTMBase`**. Original inference architecture also loads strictly and produces the same ACD/SC decisions on synthetic compatibility tokens. This establishes architectural compatibility with the original source, not identity with the slide 24 diagram or the reported experimental run.
- Original inference labels: CAMERA, FEATURES, BATTERY, PERFORMANCE, DESIGN, GENERAL, PRICE, SCREEN, SER&ACC, STORAGE; **Positive=2, Neutral=1, Negative=0**.
- Kept original serving threshold **0.40**. The original training forward default is 0.25 and inference default 0.40; no development results establish a newly optimal threshold.
- Input uses `neural-original-v1` and the pinned BKAI tokenizer. Original preprocessed training files referenced as `Train_preprocessed_with_-1.csv` / `dev_final.csv` are absent, so the full original training transform cannot be proved from the checkpoint.

### LSTM + Attention

Artifact: `ATAE_checkpoint20.pth` (the originally selected serving checkpoint; epoch 30 also exists in the sibling repository but is not silently substituted).

- Embedding **(64,000, 300)**; LSTM **300→128, unidirectional**, one layer.
- `NoQueryAttention` with a learned query, bilinear affinity, 128-dimensional attention projections; the forward path uses attention scores to weight the LSTM states. Ten ACD heads and ten SC heads, threshold **0.25**.
- No aspect embedding concatenation in the checkpoint or original forward; the class name `ATAE_LSTM` alone does not make it the theoretical ATAE described in §3.3.
- Compatible with original inference architecture with strict state load and identical compatibility-token decisions.
- Actual order: BATTERY, CAMERA, DESIGN, FEATURES, GENERAL, PERFORMANCE, PRICE, SCREEN, SER&ACC, STORAGE; **Positive=0, Negative=1, Neutral=2**.
- Uses `attention-training-v1`, extracted from the original Attention training functions: NFC, lowercasing/regex cleaning preserving digits and `!?`, original slang substitutions and Unicode symbol removal. Does not receive the unrelated PyVi transform used by the old shared UI path.
- Inherited padding/attention behavior remains unchanged, including lack of a padding mask in this attention forward. Changing it would change trained-model behavior and needs re-evaluation.

### Joint Model Share

Artifact: `CAE_checkpoint41.pth`.

- Embedding **(64,001, 150)**, BiLSTM hidden 75 each direction.
- Ten aspect-specific attention modules at embedding level and ten at BiLSTM level; aspect representations query dot-product sentiment attention at both levels.
- Concatenated 300-dimensional features; ten ACD MLPs 300→32→1 and **one shared SC MLP 300→32→3** applied across aspects.
- Dropout 0.5; original serving threshold **0.40**; `neural-original-v1`; labels same as LSTM Raw.
- Strict load and compatibility-token decisions match original Joint inference implementation.
- The parameter `embedding_layer_fc` is stored but unused in the original forward. It is retained for strict checkpoint compatibility; not silently removed or activated.

### Joint Model w/o Share

Artifact: `CAE_woshare_checkpoint20.pth`, present in the initial deployment workspace.

- Embedding **(64,001, 150)** and BiLSTM 75 per direction, with the same two-level aspect and sentiment attention structure.
- Ten ACD MLPs; **ten separate SC MLPs** (one per aspect) instead of the shared SC MLP.
- Code dropout **0.2**, threshold **0.25**, `neural-original-v1`; mappings same as LSTM Raw.
- Strict state load and numerical/threshold tests pass. Actual Vietnamese single, comparison and batch predictions succeed.
- No corresponding file exists in the recovered sibling repository's `UI/` directory. The original deployment file is preserved, but its training log, exact split membership, dropout history and reported-score provenance are unverified. Dropout rate itself is not recoverable from a state_dict.

## Checkpoint identity

All four neural hashes match the pre-edit audit:

| Artifact | SHA-256 |
| --- | --- |
| CAE_checkpoint50.pth | `54600dbbc49da088b0abdcaf7070acad175b833e083221fd3bf0aa8188fbd695` |
| ATAE_checkpoint20.pth | `175ccc5b5f8a6e627f79e519d973e3f90e3f915f7e7bcb6aaec073de27470709` |
| CAE_checkpoint41.pth | `445e7557d9e2ae70363f2aa4f886c9fafae3f949d64c83355383def7b82b799e` |
| CAE_woshare_checkpoint20.pth | `65c3cbc87e339beab966e0dd864fc6d846e593eb119771244cc6a8f6e7e44363` |
| SVM ML_Model | `b40987e0043c5e9a11d344d98e6ff31daae3baba5c9d822676a7282ef164ede3` |
| SVM vectorizer_for_ML | `061bc4a079baf9375aee51748739602bc69091497bc5f1246eb5313cd021f395` |

Three recovered neural checkpoints (Raw, Attention, Share) also match their sibling-repository copies byte-for-byte. Original architecture checks are recorded in `experiments/evaluations/original_architecture_parity.json`. Synthetic token checks establish compatibility only; they do not evaluate semantic accuracy.

## Dataset and training decisions

Recovered `Train.csv` has **7,786** rows; `Test.csv` has **2,224** rows, with the same raw five-column schema described by the report. Both are copied intact. Only these original raw splits are used; preprocessing outputs from another model are not mistaken for raw data.

Missing assets:

- Dev split of 1,112 rows referenced in the report.
- Exact preprocessed baseline/Joint training and development files.
- Original SVM random-split indices/seed and the original evaluated fitted-estimator provenance.
- Full neural training logs, exact original split membership, embedding initialization files and independently verified checkpoint-to-reported-score correspondence.
- A trained model implementing all layers in the LSTM slide diagram, or a checkpoint for the theoretical aspect-concatenated ATAE variant.

**No full-dataset model retraining was necessary for integration**, because fitted SVM artifacts were found and run successfully. A portable reconstruction is provided in `absa/cli/train_svm.py`: CountVectorizer and the same 20 RBF SVC estimators, same labels/transform, but vocabulary/classifiers fit **Train only**. Provided Dev/Test stay separate. No missing Dev is invented, no Test tuning occurs, and output goes to a new directory with metadata, mappings, hashes and explicit metrics. This train-only correction is a documented methodological change from the leaked original training script; resulting scores are not claimed as original report scores.

The test suite actually fits this trainer on **400 real labelled reviews in a temporary fixture**, reloads the saved model and verifies a test-only token is absent from its vocabulary. That temporary model is not integrated into the app and its scores are not published as project results. Default serving remains the recovered original SVM.

## Evaluation results

### Reported results (not reproduced claims)

Authoritative sources: report p. 13 Table 3 and presentation slide 39.

| Model | Reported ACD F1 (%) | Reported SC F1 (%) |
| --- | ---: | ---: |
| SVM | 75.20 | 55.20 |
| LSTM Raw | 78.15 | 60.22 |
| LSTM + Attention | 87.79 | 70.58 |
| Joint Model Share | 91.10 | 69.35 |
| Joint Model w/o Share | **93.40** | **71.60** |

Best **according to the report**: Joint Model w/o Share for both metrics. Different dropout/configuration and missing run provenance prevent isolating parameter sharing as the sole cause of the difference.

### Independently measured artifact diagnostics

Run: `python -m absa.cli.evaluate`, all **2,224 Test.csv rows**, default serving thresholds, current source-based preprocessing, CPU, fixed tokenizer revision. Full figures and identities are in `experiments/evaluations/checkpoint_evaluation.json`. These values are **not interchangeable with the report's table**.

| Model | ACD flat macro F1 (%) | SC flat macro incl. absence (%) | SC macro on gold-present aspects (%) |
| --- | ---: | ---: | ---: |
| SVM — contaminated diagnostic | 96.6842 | 92.8457 | 92.2655 |
| LSTM Raw | 88.2712 | 68.9611 | 66.1350 |
| LSTM + Attention | 88.2678 | 70.9727 | 70.7060 |
| Joint Model Share | 89.5326 | 71.6944 | 68.4748 |
| Joint Model w/o Share | 90.4334 | 73.5534 | 73.5001 |

Interpretation:

- **ACD flat macro:** flatten review×aspect binary decisions, then macro F1 over labels 0/1, matching the recovered metric function. This is not the average of per-aspect positive-class F1; the JSON also provides that separate metric.
- **SC flat macro with absence:** flatten predictions and labels, then macro F1 over -1/Positive/Negative/Neutral. The -1 class represents absence, never neutral. The recovered source includes absence in this style of metric.
- **SC on gold-present aspects:** evaluate only positions with a true aspect and macro-average the three real polarities. A model that misses a gold aspect predicts -1 and receives no credit for the actual polarity. Also provide a separate three-polarity end-to-end metric that includes false-positive aspects.
- The report does not specify enough detail to prove which precise convention/splits produced Table 3. Its prose describes macro averaging but its code flattens labels. The app names the measured metrics explicitly.
- Original SVM preprocessing/training exposes Test to fitting. Its high diagnostic score **must not be presented as held-out accuracy or evidence of improvement over the reported SVM**.
- Neural checkpoint training membership is not fully known; their results are measured on the supplied Test, not verified reproduction or guaranteed uncontaminated benchmarks.
- Ten reviews are truncated at 128 tokens for the PyVi neural pipeline; eleven for the Attention training pipeline. No truncation of this type applies to SVM.

## Validation and remaining issues

- All five models load and perform real Vietnamese inference independently. SVM artifacts have correct dimensions/parameters and verified integrity. Neural checkpoints use strict state loading and retain their original pooling/masking behavior.
- Real mixed-sentiment, multi-aspect and negation reviews are tested for schema, numerical validity, mappings and absence handling. The tests do **not** hardcode ideal semantic outputs or claim every prediction is correct.
- Regression coverage includes Unicode NFC/NFD, empty/non-text/oversized input, threshold behavior, missing/tampered artifacts, partial model failure, blank/bad CSV input, all-five-model CSV comparison, score availability, distributions, JSON/CSV export and train-only vocabulary fitting.
- **81 automated tests passed**; Ruff lint/format and `pip check` passed. Coverage also includes actual 128-token truncation for all four neural models and rejection of nonfinite model outputs. `experiments/evaluations/smoke_test.json` records actual Gradio API checks against the running app: 15 nonempty single-review predictions (3×5), five empty-input cases, availability, five-model comparison, upload of three CSV rows (including one empty review) and successful single/comparison/batch exports. Browser verification additionally confirmed the updated five-model selector/state, actual single-review results, the reported-score table and its grouped chart.
- Startup does not require eager tokenizer/model loading. The page load verifies models by actual inference and removes unavailable models from selectors with explanations. Queue/concurrency limits are shared across individual inference, comparison, model verification and CSV processing.
- CSV/JSON exports retain input row/model identity and all ten aspect decisions; errors remain errors. Results are kept in session state. Output files are only created on explicit export and removed when the process ends (Gradio cached copies have an hourly cleanup).
- The app is operational, but **the original Dev split, exact reported experiment provenance, slide-24 architecture weights and theoretical ATAE weights remain unresolved**. These cannot be recovered simply by renaming the current models. The application states these limits instead of manufacturing academic consistency.

Launch from this workspace with `.venv/bin/python main.py`.
