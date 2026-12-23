# Fresh inference for slide 40 and slide 41

Counts were independently recomputed from the frozen Test CSV labels using both the canonical label parser and a separate regular-expression parser. A: 290, B: 907, C: 983. Another 37 reviews have only OTHERS labels, outside the ten evaluated target aspects. Total: 2,217.

All seven saved models were loaded and executed again on all Test reviews using the fixed Dev thresholds. The new .npz prediction files produced every score in scores.csv and group_metrics.json. Previous predictions were opened only after each new inference pass to compare reproducibility. Independent metric checks passed.

No training, model selection or group threshold tuning was performed. The new predictions reproduce the prior decisions. See protocol.json, models/, validation.json and group_assignments.csv for provenance.
