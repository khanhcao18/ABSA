# ABSA report source

`ABSA_report.tex` is the complete editable report, not a patch or an overlay. The PDF is compiled entirely from this file and the files under `assets/`.

## Compile

Run these commands from this directory with a LaTeX installation containing pdfLaTeX:

```sh
pdflatex -interaction=nonstopmode -halt-on-error ABSA_report.tex
pdflatex -interaction=nonstopmode -halt-on-error ABSA_report.tex
```

Upload the complete directory, including `assets/`, to Overleaf, or unzip the source package and compile locally. Rebuilding the charts is optional: the generated PDFs required by LaTeX are included.

## Revision details

- Expanded Section 4 into seven pages covering SVM geometry/soft margins/kernels, LSTM gates, attention, joint prediction, transformer pretraining, and the two ABSA encoders.
- Reused five supplied instructional images, organised into four numbered diagrams. Diagram numbering is separate from the three empirical figures.
- Filled the five student IDs using the supplied values. Omitted Member Contributions at the user's request.
- Applied the prose, metric, threshold, citation, and layout corrections supplied in the review.
- Retained all experimental table values. `verification.json` records checks against the preceding verified PDF: 319 numerical table cells match, including dataset counts and results. Table 2 is a reformatted configuration table.
- Figure 1 preserves the original vector bootstrap plot. Figure 2 uses the same 70 rounded heatmap cells, with full aspect labels. Figure 3 uses the existing saved group metrics; no model was retrained and no threshold was changed.
- The original report PDFs and experiment files remain unchanged.

## Optional chart regeneration

With Python, NumPy and matplotlib installed:

```sh
python build_charts.py
```

The script reads the bundled `group_metrics.csv`; the heatmap's existing rounded values are recorded in both the script and `per_aspect_chart_values.csv`. This generates figures only, not new experimental results.
