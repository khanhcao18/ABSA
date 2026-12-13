# Unified ABSA evaluation adapters

The current driver evaluates saved local models; it never trains or modifies them.

A future pretrained Transformer adapter (PhoBERT, BamiBERT or CafeBERT) must expose:

- `name`, `path`, `config`, `metadata` (model/tokenizer/data/checkpoint hashes and score semantics).
- `default_threshold`, and `predict(texts, batch_size)` returning real `aspect_scores` of shape `[N,10]`, unmasked `raw_sentiments` `[N,10]`, and `sentiment_scores` `[N,10,3]` or `None`.
- Canonical aspect order `m_ml.ASPECTS`; polarity order Positive, Negative, Neutral; absent/unresolved `-1`.
- `inputs(texts)` for auditing actual token-ID collisions if tokenization differs.

Keep absent distinct from Neutral. Do not mask sentiment-head predictions before gold-aspect SC evaluation. Do not invent probabilities for margin-only models. Fit/tokenize using the adapter's documented trained preprocessing and saved tokenizer, not a new vocabulary fit on Test. Use Dev alone for threshold selection and checkpoint selection. Reuse the frozen common Test IDs, or explicitly version and re-evaluate every baseline if a new tokenizer reveals additional Train/Dev input collisions. Measure latency with the same CPU/thread/batch/warmup/repeat scope. Preserve raw predictions and checksums.

`metrics.measure` and `metrics.select_threshold` are architecture-independent. Additional Transformers are not implemented or trained here.
