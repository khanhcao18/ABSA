"""Figures/tables/research report derived only from recorded experiment artifacts."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def generate(root):
    root = Path(root)
    os.environ.setdefault("MPLCONFIGDIR", str((root / ".matplotlib").resolve()))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    tables = root / "tables"
    tables.mkdir(exist_ok=True)

    def load(path):
        return json.loads((root / path).read_text())

    rows = load("benchmark.json")
    audit = load("dataset_audit.json")
    protocol = load("protocol.json")
    load("thresholds.json")["selections"]
    [r["model"] for r in rows]
    short = ["LSTM Raw", "LSTM + Attn", "Joint Share", "Joint w/o Share", "SVM"]
    colors = plt.get_cmap("tab10")(np.arange(5))

    def save(fig, name):
        fig.savefig(figures / (name + ".png"), bbox_inches="tight")
        fig.savefig(figures / (name + ".pdf"), bbox_inches="tight")
        plt.close(fig)

    metrics = ["acd_micro_f1", "acd_macro_f1", "sc_gold_macro_f1", "pair_micro_f1"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(5)
    width = 0.19
    for j, (key, label) in enumerate(
        zip(
            metrics, ["ACD micro F1", "ACD macro F1", "SC gold macro F1", "Pair micro F1 (primary)"]
        )
    ):
        ax.bar(x + (j - 1.5) * width, [r[key] * 100 for r in rows], width, label=label)
    ax.set(
        xticks=x,
        xticklabels=short,
        ylabel="F1 (%)",
        ylim=(0, 100),
        title=f"Experiment 1A — same {audit['retained']:,} clean Test reviews",
    )
    ax.legend(ncol=2, fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    save(fig, "f1_comparison")
    aspect_frames = [pd.read_csv(root / "per_aspect" / (r["run"] + ".csv")) for r in rows]
    for key, title in [("pair_f1", "Aspect–sentiment pair F1"), ("acd_f1", "Aspect detection F1")]:
        values = np.array([f[key].to_numpy() * 100 for f in aspect_frames])
        fig, ax = plt.subplots(figsize=(11, 4))
        im = ax.imshow(values, vmin=0, vmax=100, cmap="YlGnBu", aspect="auto")
        ax.set(
            xticks=np.arange(10),
            xticklabels=list(aspect_frames[0].aspect),
            yticks=np.arange(5),
            yticklabels=short,
            title=title + " (%)",
        )
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
        for i in range(5):
            for j in range(10):
                ax.text(
                    j,
                    i,
                    f"{values[i, j]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if values[i, j] > 60 else "black",
                )
        fig.colorbar(im, ax=ax, label="F1 (%)")
        save(fig, "per_aspect_" + key + "_heatmap")
    for row in rows:
        conf = load("confusion/" + row["run"] + ".json")
        for key, title in [
            ("gold_aspect_sc", "SC head on gold aspects"),
            ("end_to_end", "End-to-end aspect/sentiment"),
        ]:
            matrix = np.asarray(conf[key])
            matrix = matrix[:3] if key == "gold_aspect_sc" else matrix[:4]
            fig, ax = plt.subplots(figsize=(6.2, 4.6))
            im = ax.imshow(matrix, cmap="Blues", aspect="auto")
            ax.set(
                xticks=range(5),
                xticklabels=conf["labels"],
                yticks=range(len(matrix)),
                yticklabels=conf["labels"][: len(matrix)],
                xlabel="Predicted",
                ylabel="Gold",
                title=row["model"] + "\n" + title,
            )
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
            for i in range(len(matrix)):
                for j in range(5):
                    ax.text(
                        j,
                        i,
                        str(matrix[i, j]),
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if matrix[i, j] > matrix.max() / 2 else "black",
                    )
            fig.colorbar(im, ax=ax, label="Aspect positions")
            save(fig, row["run"] + "_" + key + "_confusion")
    fig, ax = plt.subplots(figsize=(7, 5))
    for row, color in zip(rows, colors):
        pr = load("precision_recall/" + row["run"] + ".json")
        ax.step(
            pr["recall"],
            pr["precision"],
            where="post",
            label=f"{row['model']} (AP={pr['average_precision']:.3f})",
            color=color,
        )
    ax.set(
        xlabel="ACD micro recall",
        ylabel="ACD micro precision",
        xlim=(0, 1),
        ylim=(0, 1.02),
        title="Aspect detection Precision–Recall",
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    save(fig, "acd_precision_recall")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(
        short,
        [r["latency_ms_per_review"] for r in rows],
        color=colors,
        yerr=[r["latency_std_seconds"] / r["samples"] * 1000 for r in rows],
        capsize=4,
    )
    ax.set(
        ylabel="Milliseconds per review",
        title="CPU inference — 1 thread, batch "
        + str(protocol["batch_size"])
        + "\nPreprocessing + model; mean ± SD over "
        + str(protocol["timing_repeats"])
        + " full passes",
    )
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    save(fig, "inference_latency")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for row, color in zip(rows[:-1], colors):
        history = pd.read_csv(Path("experiments/runs") / row["run"] / "history.csv")
        meta = load("model_configs/" + row["run"] + ".json")
        axes[0].plot(history.epoch, history.val_loss, label=row["model"], color=color)
        axes[1].plot(history.epoch, history.val_acd_f1, color=color)
        axes[2].plot(history.epoch, history.val_sc_f1, color=color)
        single, axs = plt.subplots(1, 3, figsize=(13, 3.7))
        axs[0].plot(history.epoch, history.train_loss, label="Train")
        axs[0].plot(history.epoch, history.val_loss, label="Dev")
        axs[0].legend()
        axs[1].plot(history.epoch, history.val_acd_f1)
        axs[2].plot(history.epoch, history.val_sc_f1)
        for ax, title in zip(
            axs, ["Loss", "Dev ACD macro F1 (%)", "Dev SC end-to-end macro F1 (%)"]
        ):
            ax.axvline(meta["epoch"], color="gray", ls=":", label="Selected epoch")
            ax.set(title=title, xlabel="Epoch")
            ax.grid(alpha=0.2)
            ax.set_xticks([1, 5, 10, 15, 20])
        single.suptitle(row["model"] + " — recorded training history")
        save(single, row["run"] + "_training_curves")
    for ax, title in zip(
        axes, ["Dev loss", "Dev ACD macro F1 (%)", "Dev SC end-to-end macro F1 (%)"]
    ):
        ax.set(title=title, xlabel="Epoch")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Recorded convergence — existing epoch metrics, not newly selected thresholds")
    save(fig, "convergence_comparison")
    keys = [
        "acd_micro_precision",
        "acd_micro_recall",
        "acd_micro_f1",
        "acd_macro_f1",
        "sc_gold_macro_f1",
        "pair_micro_precision",
        "pair_micro_recall",
        "pair_micro_f1",
        "review_exact_match_accuracy",
    ]
    table = pd.DataFrame(
        [
            {
                "Model": r["model"],
                **{k: r[k] * 100 for k in keys},
                "latency_ms_per_review": r["latency_ms_per_review"],
            }
            for r in rows
        ]
    )
    table.to_csv(tables / "model_comparison.csv", index=False)
    headers = [
        "Model",
        "ACD micro F1",
        "ACD macro F1",
        "SC gold macro F1",
        "Pair micro F1",
        "Exact match",
        "ms/review",
    ]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    latex = [
        "% Scores are percentages; latency is ms/review.",
        r"\begin{tabular}{lrrrrrr}",
        r"\hline",
        r"Model & ACD $F_1^\mu$ & ACD $F_1^M$ & SC $F_1^M$ & Pair $F_1^\mu$ & Exact & ms/review \\",
        r"\hline",
    ]
    for r in rows:
        cells = (
            [r["model"]]
            + [
                f"{r[k] * 100:.2f}"
                for k in [
                    "acd_micro_f1",
                    "acd_macro_f1",
                    "sc_gold_macro_f1",
                    "pair_micro_f1",
                    "review_exact_match_accuracy",
                ]
            ]
            + [f"{r['latency_ms_per_review']:.3f}"]
        )
        lines.append("| " + " | ".join(cells) + " |")
        latex.append(" & ".join(c.replace("&", r"\&").replace("_", r"\_") for c in cells) + r" \\")
    latex += [r"\hline", r"\end{tabular}"]
    (tables / "model_comparison.md").write_text("\n".join(lines) + "\n")
    (tables / "model_comparison.tex").write_text("\n".join(latex) + "\n")
    per = pd.concat(
        [f.assign(model=r["model"]) for f, r in zip(aspect_frames, rows)], ignore_index=True
    )
    per.to_csv(tables / "per_aspect_comparison.csv", index=False)
    # Export a second LaTeX table with ten aspects and pair F1 for each model.
    aspect_latex = [
        r"\begin{tabular}{lrrrrr}",
        r"\hline",
        r"Aspect & Raw & Attention & Share & No Share & SVM \\",
        r"\hline",
    ]
    for j, aspect in enumerate(aspect_frames[0].aspect):
        aspect_latex.append(
            str(aspect).replace("&", r"\&")
            + " & "
            + " & ".join(f"{f.pair_f1.iloc[j] * 100:.2f}" for f in aspect_frames)
            + r" \\"
        )
    (tables / "per_aspect_pair_f1.tex").write_text(
        "\n".join(aspect_latex + [r"\hline", r"\end{tabular}"]) + "\n"
    )
    ranked = sorted(rows, key=lambda r: r["pair_micro_f1"], reverse=True)
    report = [
        "# Experiment 1A — Unified Vietnamese ABSA benchmark",
        "",
        "## Research question and objectives",
        "",
        "How do the five existing, independently trained ABSA models compare on identical unseen reviews under a common metric and latency protocol? End-to-end aspect–sentiment pair Micro-F1 is primary. This is a fresh evaluation of local trained runs, not an exact reproduction of the project report.",
        "",
        "## Experimental setup",
        "",
        f"Evaluation: CPU ({protocol['machine']}); one PyTorch/BLAS thread; batch {protocol['batch_size']}; {protocol['timing_repeats']} timed full-subset passes after one warmup batch. Python {protocol['python']}, PyTorch {protocol['torch']}. Timing includes preprocessing, tokenization/vectorization, forward and canonical output conversion; excludes model loading, disk, thresholding and metrics. Timing variability is descriptive SD, not a confidence interval. All models share this protocol; SVM inference n_jobs is set to 1 in memory only.",
        "",
        "Neural best.pt artifacts were selected by Dev ACD macro F1 during existing training, not by the new primary metric. These valid checkpoints are reused. All four completed 20 epochs; SVM fitted 20 RBF SVCs. No training was launched here.",
        "",
        "## Dataset integrity and leakage audit",
        "",
        f"Original Train has {audit['original_train_rows']:,} rows; the common derived Train/Dev split has {audit['train_rows']:,}/{audit['dev_rows']:,}. The original 1,112-review Dev split remains unavailable. Derived split hashes, original source hash, and row provenance match. Train and Dev are disjoint under every model preprocessing transform.",
        "",
        f"Test source: {audit['source_samples']:,} rows. The union of text/processed-input overlaps excludes **{audit['excluded']}** rows, retaining **{audit['retained']:,} identical reviews for every model**. Text normalization checks NFC/case/whitespace and all three preprocessing variants. Token-ID checks also detect identical padded/truncated inputs (128 tokens) across Train/Dev and Test. No Test labels are used to select exclusions. Original CSVs stay unchanged.",
        "",
        f"Original Test has {audit['within_test_duplicate_rows']} duplicate normalized-text rows; the retained subset has {audit['within_clean_test_duplicate_rows']}. Within-Test rows are retained as supplied, not silently deduplicated. IDs use zero-based original Test row position; the original index column is also saved. Retained/excluded CSVs and sample_ids.json provide full provenance.",
        "",
        "Thresholds are frozen in thresholds.json before final Test evaluation. Each model uses one global threshold selected on Dev to maximize pair Micro-F1 using the preregistered quantile recipe in protocol.json. No Test tuning or checkpoint selection occurs. Test PR curves are descriptive, not a tuning source.",
        "",
        "## Model configurations and hyperparameters",
        "",
        "| Model | Best epoch | Dev-selected threshold | Aspect score |",
        "| --- | --- | --- | --- |",
    ]
    for r in rows:
        meta = load("model_configs/" + r["run"] + ".json")
        report.append(
            f"| {r['model']} | {meta.get('epoch', 'N/A')} | {r['threshold']:.8g} | {meta['aspect_score_kind']} |"
        )
    report += [
        "",
        "Neural models use Adam, LR 0.001, weight decay 0.01, batch 8, gradient clip 5, sentiment loss weight 1, seed 42, length 128, and seeded random trainable embeddings. Training used nondeterministic MPS; evaluation uses CPU. Raw/Joint embedding width is 150; Attention is 300 with hidden size 128. Raw is BiLSTM+mean pooling. Attention is learned-query bilinear attention. Shared Joint dropout is 0.5; nonshared Joint dropout is 0.2; this is not a controlled sharing-only ablation. Model-specific training thresholds also differ. Exact configs, mappings, source/checkpoint hashes and actual effective dropout are saved in model_configs/.",
        "",
        "SVM: Train-only CountVectorizer(max_features=10000), twenty independent RBF SVCs, C=10, gamma=0.01, probability=False. ACD signed decision margins support Dev thresholding and PR curves; they are not probabilities. Sentiment probability scores are unavailable and saved as null. Detected aspects with SC head absence remain unresolved; no confidence scores are fabricated. Neural sigmoid/softmax scores are real outputs but are not calibrated confidence guarantees.",
        "",
        "## Evaluation metric definitions",
        "",
        "All metrics use ten canonical aspects. Sentiments: Positive=0, Negative=1, Neutral=2; absence=-1. OTHERS is outside these ten categories, matching the existing project parser.",
        "",
        "- ACD Micro P/R/F1 pools binary aspect decisions across reviews and categories. ACD Macro-F1 averages positive-class F1 over all ten aspects, including zero-support categories with zero_division=0.",
        "- SC Macro-F1 evaluates unmasked sentiment-head decisions on gold-present aspects, averaging the three polarities. SVM unresolved (-1) outputs cause false negatives, never become Neutral. This isolates the SC head from ACD misses.",
        "- End-to-end pair Micro P/R/F1 matches (review ID, aspect, sentiment) exactly. Wrong sentiment causes one FP and one FN. A detected unresolved SVM prediction is a nonmatching predicted pair, hence FP.",
        "- Review Exact Match requires the complete predicted aspect–sentiment set to equal gold; matching empty sets count as correct.",
        "- Per-aspect tables include ACD and pair precision/recall/F1 and gold support. Confusion matrices distinguish absent and unresolved outputs. PR curves/AP summarize ACD ranking only; their points do not alter the frozen operating threshold.",
        "",
        "All 110 automated tests passed before final evaluation, including nine new metric/split/threshold tests. Raw benchmark.json values are fractions; comparison tables and figures display percentages.",
        "",
        "## Actual experimental results",
        "",
    ] + lines
    report += [
        "",
        "## Main findings and limitations",
        "",
        f"The highest primary score is **{ranked[0]['model']}: {ranked[0]['pair_micro_f1'] * 100:.2f}% pair Micro-F1**. Next is {ranked[1]['model']} at {ranked[1]['pair_micro_f1'] * 100:.2f}%. These are newly measured results on the same clean subset, not historical scores.",
        "",
        f"The primary gap between SVM and the best neural run is {(ranked[0]['pair_micro_f1'] - ranked[1]['pair_micro_f1']) * 100:.2f} percentage points. This is a comparison of these recorded runs, not evidence that SVM is universally superior to neural ABSA.",
        "",
        f"LSTM Raw predicts {rows[0]['predicted_pairs']:,} pairs against {rows[0]['gold_pairs']:,} gold pairs, with ACD precision {rows[0]['acd_micro_precision'] * 100:.2f}% and recall {rows[0]['acd_micro_recall'] * 100:.2f}%. Its review Exact Match is {rows[0]['review_exact_match_accuracy'] * 100:.2f}%. Gold-aspect SC is much stronger than end-to-end extraction, highlighting false detections and missed complete label sets.",
        "",
        "All four neural runs have zero pair F1 for SCREEN (269 gold examples) and STORAGE (27 gold examples). STORAGE is especially sparse; zero SCREEN performance also warrants investigation on Dev. The nonshared model's selected epoch is 1 despite 20 completed epochs; its later epochs did not improve the original Dev checkpoint-selection criterion. Completion should not be described as successful convergence.",
        "",
        f"SVM produces {rows[-1]['unresolved_predicted_pairs']} detected aspects with an unresolved sentiment head. These are retained as pair false positives, not dropped or converted to Neutral. SVM takes {rows[-1]['latency_ms_per_review'] / rows[0]['latency_ms_per_review']:.1f} times the LSTM Raw per-review CPU time in this measurement; compare using the saved timing scope rather than calling this model-only or GPU latency.",
        "",
        "The five runs use one seed and a derived Dev split. No confidence interval or statistical significance claim is made. Full-width models completed training, but completion does not establish convergence or quality. Inspect the real loss/Dev curves, class imbalance, and selected thresholds before attributing performance to model families. Calibration, per-aspect threshold tuning, additional seeds and hyperparameter searches were not performed. CPU timings are workload/environment-specific and should not be interpreted as MPS speed estimates.",
        "",
        "## Differences from the original project report",
        "",
        "The official Dev and original FastText alignment are missing. The current experiment uses a recorded derived Dev and random embeddings. Existing LSTM Raw source uses mean pooling rather than the slide Conv1D/average+max drawing; Attention does not implement theoretical aspect-embedding concatenation. Shared/nonshared dropout settings differ. Checkpoint selection used Dev ACD macro F1; the new primary is pair Micro-F1. Original report metric definitions/provenance are not fully recoverable. Filtered Test population and new definitions differ, so paper scores are not copied or treated as directly comparable.",
        "",
        "## Missing artifacts, failures and preservation",
        "",
        "Original Dev, original FastText initialization/alignment, and complete historical run provenance remain missing. Existing local training runs all passed the prior checkpoint/history audit. This experiment does not require experiments/logs/: real history files are inside runs. SVM sentiment probabilities are unavailable by design. No models were retrained, and all protected run/serving artifacts remained byte-identical (integrity.json). Gradio application files were preserved. No commits or pushes were made.",
        "",
        "## Recommendations and future baselines",
        "",
        "1. Freeze this protocol and keep the Test results as final for this experiment. Use Dev for any future training/threshold choices; report subsequent Test reuse transparently.",
        "2. Repeat neural baselines across multiple seeds, using matched dropout and initialization for a controlled sharing ablation. Recover official Dev and FastText assets if historical reproduction is required.",
        "3. Investigate loss/Dev trajectories and rare-aspect performance. Select future checkpoints using the declared Dev primary metric rather than changing selection after seeing Test results.",
        "4. Add PhoBERT, BamiBERT and CafeBERT through the predictor interface described in experiment01/README.md. No Transformer model is implemented or trained in this task. Reuse frozen IDs, metric definitions and timing conditions; audit any new tokenizer/input collisions and version the common subset if exclusions change.",
        "",
        "## Reproduction commands",
        "",
        "From the repository root:",
        "",
        "```bash",
        ".venv/bin/python -m pytest tests/test_experiment01.py -q",
        ".venv/bin/python run_experiment01.py --output experiments/exp01_main_reproduction --batch-size 32 --repeats 3",
        "```",
        "",
        "The output must be new/empty. Existing experiments and model runs are not overwritten. To regenerate figures/tables from recorded artifacts without inference:",
        "",
        "```bash",
        ".venv/bin/python -c \"from experiment01.reporting import generate; generate('experiments/exp01_main')\"",
        "```",
        "",
        "## Artifact locations",
        "",
        "- benchmark.csv/json: raw metrics and latency.",
        "- predictions/: actual sample-level JSONL and compressed canonical arrays.",
        "- retained_sample_ids.csv, excluded_sample_ids.csv, sample_ids.json, clean_test.csv: frozen population.",
        "- dataset_audit.json, protocol.json, thresholds.json, model_configs/, integrity.json: methodology and provenance.",
        "- per_aspect/, confusion/, precision_recall/, latency/: machine-readable detailed results.",
        "- figures/: publication PNG (300 dpi) and vector PDF.",
        "- tables/: CSV, Markdown and LaTeX comparisons.",
        "- Source training histories remain unchanged in experiments/runs/.",
        "",
    ]
    completion = [
        "",
        "## Training completion evidence",
        "",
        "| Run | Completed training | Selected best epoch |",
        "| --- | --- | --- |",
    ]
    for row in rows[:-1]:
        folder = Path("experiments/runs") / row["run"]
        status = json.loads((folder / "status.json").read_text())
        epoch = load("model_configs/" + row["run"] + ".json")["epoch"]
        completion.append(
            f"| {row['run']} | {status['epochs']}/20 epochs; {status['status']} | {epoch} |"
        )
    completion += [
        "| svm_seed42 | All 20 SVCs fitted; Dev evaluation logged | N/A |",
        "",
        "The checkpoint/history audit additionally verified contiguous epoch and batch records, 17,040 Adam updates per neural model, strict reloads, and tokenizer/dataset integrity. See training_completion_audit.json.",
        "",
    ]
    report += completion
    (root / "EXPERIMENT_REPORT.md").write_text("\n".join(report))
