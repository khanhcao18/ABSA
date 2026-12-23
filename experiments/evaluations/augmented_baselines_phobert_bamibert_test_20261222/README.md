# Test scores: five baselines, PhoBERT and BamiBERT

All seven models use the same 2,217 frozen Test reviews (6,695 gold pairs). scores.csv contains percentages; benchmark.json contains fractions. SC gold F1 is macro F1 over sentiment on gold-present aspects. Pair micro F1 measures end-to-end aspect/sentiment pairs.

BamiBERT is the completed run's Dev-best checkpoint, epoch 16. Its global threshold is fixed on Dev before Test inference. The first six models reuse the prior verified predictions verbatim; every score was independently recomputed. Input audits found no Train/Dev overlap under each model's text and token preprocessing. No figures were generated.
