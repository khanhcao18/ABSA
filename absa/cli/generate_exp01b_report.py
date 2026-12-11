"""Combine only measured common-ID results; pending Transformers never receive invented scores."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from experiment01.metrics import measure
from training.data import sha256
from transformer_absa.common import MODELS, ROOT, write_csv, write_json
from transformer_absa.evaluation import frozen_frame, load_protocol

LITERATURE_SOURCE = "https://github.com/Nhantran65/GoiBERT#complete-results-all-15-metrics"
LITERATURE = [
    ("PhoBERT-v2", 89.32, 84.05),
    ("ViSoBERT", 88.93, 83.77),
    ("BamiBERT", 89.26, 84.41),
    ("GoiBERT-base", 89.30, 83.94),
    ("GoiBERT-large", 89.81, 84.78),
    ("CafeBERT", 90.05, 85.98),
]


def generate(protocol_path=None, efficiency_file=None):
    path, protocol = load_protocol(protocol_path)
    frame, ids, _ = frozen_frame(path, protocol)
    for folder in [
        "configs",
        "runs",
        "smoke_tests",
        "predictions",
        "metrics",
        "logs",
        "figures",
        "tables",
    ]:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    rows = json.loads((path.parent / "experiment1a_common_metrics.json").read_text())
    baseline_config = {}
    for row in rows:
        row["status"] = "measured_1a_predictions"
        row["source_experiment"] = "1A"
        folder = Path("experiments/runs") / row["run"]
        config_path = folder / ("metadata.json" if row["model"] == "SVM" else "config.json")
        cfg = json.loads(config_path.read_text())
        baseline_config[row["model"]] = cfg
        row["total_parameters"] = cfg.get("parameter_count")
        row["checkpoint_size_bytes"] = (
            sum((folder / n).stat().st_size for n in ["ML_Model", "vectorizer_for_ML"])
            if row["model"] == "SVM"
            else (folder / "best.pt").stat().st_size
        )
    for metrics_path in (ROOT / "metrics").glob("*/metrics.json"):
        result = json.loads(metrics_path.read_text())
        if result.get("evaluation_version") != protocol["version"]:
            continue
        data = np.load(metrics_path.parent / "predictions.npz")
        if data["sample_ids"].tolist() != ids:
            raise ValueError("A Transformer result uses different common Test IDs")
        actual = measure(
            data["gold_aspects"],
            data["gold_sentiments"],
            data["predicted_aspects"],
            data["raw_sentiments"],
        )
        if not np.isclose(actual["pair_micro_f1"], result["pair_micro_f1"]):
            raise ValueError("Transformer recorded metric does not match saved predictions")
        result.update(
            status="measured_full_run",
            source_experiment="1B",
            metrics_directory=str(metrics_path.parent),
        )
        rows.append(result)
    pending = []
    for name, spec in MODELS.items():
        if not any(r["model"] == name for r in rows):
            pending.append(
                dict(
                    model=name,
                    status="pending_full_training_and_final_evaluation",
                    source_experiment="1B",
                    pretrained_identifier=spec["identifier"],
                    evaluation_version=protocol["version"],
                    samples=None,
                    pair_micro_f1=None,
                    acd_micro_f1=None,
                    acd_macro_f1=None,
                    sc_gold_macro_f1=None,
                    sc_gold_accuracy=None,
                    note="Optional gated encoder; not downloaded"
                    if name == "goibert"
                    else (
                        "Large encoder; use CUDA; tokenizer audited only"
                        if name == "cafebert"
                        else "Real pretrained smoke passed; full training intentionally not launched"
                    ),
                )
            )
    write_json(ROOT / "metrics/combined_benchmark.json", rows + pending)
    csv_keys = [
        "model",
        "status",
        "source_experiment",
        "samples",
        "acd_micro_precision",
        "acd_micro_recall",
        "acd_micro_f1",
        "acd_macro_f1",
        "sc_gold_accuracy",
        "sc_gold_macro_f1",
        "pair_micro_precision",
        "pair_micro_recall",
        "pair_micro_f1",
        "review_exact_match_accuracy",
        "total_parameters",
        "checkpoint_size_bytes",
        "evaluation_version",
    ]
    write_csv(
        ROOT / "tables/combined_benchmark.csv",
        [{k: r.get(k) for k in csv_keys} for r in rows + pending],
    )
    literature = []
    for name, detection, pair in LITERATURE:
        literature.append(
            dict(
                model=name,
                detection_f1_percent=detection,
                pair_micro_f1_percent=pair,
                source=LITERATURE_SOURCE,
                source_paper="https://arxiv.org/abs/2610.30067",
                values_verified_in_readme=True,
                split="Official 7786/1112/2224 splits; reference archive hashes match source manifest; our derived Dev/clean Test differ",
                label_treatment="Source code: absence=0, Positive=1, Negative=2, Neutral=3; OTHERS detection-only code 4. Ten four-class polarity slots plus binary OTHERS",
                metric_definition="Source metric code: detection includes all 11 slots; pair micro-F1 excludes OTHERS. Our ACD has ten slots; downstream architectures differ",
                training="GoiBERT uses OOF task distillation and LLRD; released backbone alone does not reproduce this"
                if name.startswith("GoiBERT")
                else "Source first-token dense/tanh head with per-slot cross-entropy. BamiBERT ViSFD: 30 epochs, batch 32, microbatch 16, LR 5e-5; unlike our 5-epoch two-head baseline",
                directly_comparable=False,
                result_origin="externally_reported_not_our_measurement",
            )
        )
    write_json(ROOT / "tables/literature_benchmark.json", literature)
    write_csv(ROOT / "tables/literature_benchmark.csv", literature)
    # Actual counts from full-width smoke models are valid size measurements, never quality scores.
    smoke = []
    for folder in sorted((ROOT / "smoke_tests").iterdir()):
        if not (folder / "status.json").exists():
            continue
        status = json.loads((folder / "status.json").read_text())
        if not (folder / "config.json").exists():
            smoke.append(dict(run=folder.name, status=status["status"], error=status.get("error")))
            continue
        config = json.loads((folder / "config.json").read_text())
        evidence = (
            json.loads((folder / "training_verification.json").read_text())
            if (folder / "training_verification.json").exists()
            else {}
        )
        replay = (
            json.loads((folder / "reload_mps.json").read_text())
            if (folder / "reload_mps.json").exists()
            else None
        )
        smoke.append(
            dict(
                run=folder.name,
                model=config["model_name"],
                status=status["status"],
                train=config["actual_train_samples"],
                dev=config["actual_dev_samples"],
                batch_size=config["batch_size"],
                max_length=config["max_length"],
                epochs=status["completed_epochs"],
                optimizer_updates=status["optimizer_updates"],
                trainable_parameters=config["trainable_parameters"],
                total_parameters=config["total_parameters"],
                training_seconds=status["training_seconds"],
                evidence=evidence,
                reload_verified=bool(replay and replay["status"] == "passed"),
                resources=status["resources"],
                not_benchmark=True,
            )
        )
    write_json(ROOT / "smoke_tests/summary.json", smoke)
    os.environ.setdefault("MPLCONFIGDIR", str((ROOT / "cache/matplotlib").resolve()))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    def save(fig, name):
        for extension in ["png", "pdf"]:
            fig.savefig(ROOT / "figures" / (name + "." + extension), bbox_inches="tight")
        plt.close(fig)

    names = [r["model"] for r in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for j, (key, label) in enumerate(
        [
            ("acd_micro_f1", "ACD micro F1"),
            ("acd_macro_f1", "ACD macro F1"),
            ("sc_gold_macro_f1", "SC gold macro F1"),
            ("pair_micro_f1", "Pair micro F1 (primary)"),
        ]
    ):
        ax.bar(x + (j - 1.5) * 0.19, [r[key] * 100 for r in rows], 0.19, label=label)
    ax.set(
        xticks=x,
        xticklabels=names,
        ylabel="F1 (%)",
        ylim=(0, 100),
        title=f"Measured common-ID results: {len(ids):,} reviews\nTransformer full runs pending unless explicitly shown",
    )
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    ax.legend(ncol=2, fontsize=8)
    save(fig, "combined_f1")
    # Fresh per-aspect tables and confusion figures from actual common-ID predictions.
    aspects = []
    for row in rows:
        if row["source_experiment"] == "1A":
            data = np.load(Path(protocol["experiment_a"]) / "predictions" / f"{row['run']}.npz")
            selection = protocol["retained_parent_positions"]
        else:
            data = np.load(Path(row["metrics_directory"]) / "predictions.npz")
            selection = list(range(len(ids)))
        gc = data["gold_aspects"][selection]
        gs = data["gold_sentiments"][selection]
        pc = data["predicted_aspects"][selection]
        ps = data["raw_sentiments"][selection]
        per = measure(gc, gs, pc, ps)["per_aspect"]
        aspects.append(per)
        slug = row["model"].lower().replace(" ", "_").replace("/", "_")
        write_csv(ROOT / "tables" / (slug + "_per_aspect.csv"), per)
        cm = confusion_matrix(
            gs[gc.astype(bool)],
            np.where(ps[gc.astype(bool)] < 0, 3, ps[gc.astype(bool)]),
            labels=[0, 1, 2, 3],
        )
        fig, ax = plt.subplots(figsize=(5, 3.5))
        image = ax.imshow(cm[:3], cmap="Blues", aspect="auto")
        ax.set(
            xticks=range(4),
            xticklabels=["Positive", "Negative", "Neutral", "Unresolved"],
            yticks=range(3),
            yticklabels=["Positive", "Negative", "Neutral"],
            xlabel="Predicted sentiment head",
            ylabel="Gold",
            title=row["model"] + " — gold-aspect SC",
        )
        for i in range(3):
            for j in range(4):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                )
        fig.colorbar(image, ax=ax)
        save(fig, slug + "_sentiment_confusion")
        write_json(
            ROOT / "metrics" / (slug + "_sentiment_confusion.json"),
            dict(labels=["Positive", "Negative", "Neutral", "Unresolved"], counts=cm.tolist()),
        )
    heat = np.asarray([[p["pair_f1"] * 100 for p in per] for per in aspects])
    fig, ax = plt.subplots(figsize=(10, 4))
    image = ax.imshow(heat, aspect="auto", vmin=0, vmax=100, cmap="YlGnBu")
    ax.set(
        xticks=range(10),
        xticklabels=[p["aspect"] for p in aspects[0]],
        yticks=range(len(rows)),
        yticklabels=names,
        title="Measured per-aspect pair F1 (%)",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.colorbar(image, ax=ax)
    save(fig, "per_aspect_pair_f1")
    sizes = [
        dict(
            model=r["model"],
            checkpoint_size_bytes=r["checkpoint_size_bytes"],
            total_parameters=r.get("total_parameters"),
            measurement="Full-run checkpoint",
        )
        for r in rows
    ]
    for name in ["phobert", "bamibert"]:
        run = next((s for s in smoke if s.get("model") == name and s["status"] == "complete"), None)
        if run and not any(r["model"] == name for r in sizes):
            status = json.loads((ROOT / "smoke_tests" / run["run"] / "status.json").read_text())
            sizes.append(
                dict(
                    model=name,
                    checkpoint_size_bytes=status["checkpoint_bytes"]["best.pt"],
                    total_parameters=run["total_parameters"],
                    measurement="Actual full-width smoke architecture; not trained benchmark",
                )
            )
    write_csv(ROOT / "tables/model_sizes.csv", sizes)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar([s["model"] for s in sizes], [s["checkpoint_size_bytes"] / 1024**2 for s in sizes])
    ax.set(
        ylabel="Best-checkpoint MiB",
        title="Actual checkpoint sizes — Transformer sizes from full-width smoke runs",
    )
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    save(fig, "model_sizes")
    # Preserve historical metric names: these are not the new Transformer pair metric.
    for row in rows:
        if row["source_experiment"] != "1A" or row["model"] == "SVM":
            continue
        history = pd.read_csv(Path("experiments/runs") / row["run"] / "history.csv")
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
        axes[0].plot(history.epoch, history.train_loss, label="Train")
        axes[0].plot(history.epoch, history.val_loss, label="Dev")
        axes[0].legend()
        axes[1].plot(history.epoch, history.val_acd_f1)
        axes[2].plot(history.epoch, history.val_sc_f1)
        for ax, title in zip(
            axes,
            [
                "Recorded loss (1A definition)",
                "Dev ACD macro F1 (%)",
                "Dev SC end-to-end macro F1 (%)",
            ],
        ):
            ax.set(title=title, xlabel="Epoch", xticks=[1, 5, 10, 15, 20])
        fig.suptitle(row["model"] + " — existing 1A training, not retrained")
        save(fig, row["run"] + "_existing_training_curves")
    # Loss curves have explicit smoke labels, never invented future epochs.
    for folder in [*(ROOT / "smoke_tests").iterdir(), *(ROOT / "runs").iterdir()]:
        if not folder.is_dir() or not (folder / "history.csv").exists():
            continue
        history = pd.read_csv(folder / "history.csv")
        config = json.loads((folder / "config.json").read_text())
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
        axes[0].plot(history.epoch, history.train_loss, "o-", label="Train")
        axes[0].plot(history.epoch, history.val_loss, "o-", label="Dev")
        axes[0].legend()
        axes[1].plot(history.epoch, history.val_acd_macro_f1 * 100, "o-")
        axes[2].plot(history.epoch, history.val_pair_micro_f1 * 100, "o-")
        for ax, title in zip(axes, ["Loss", "Dev ACD macro F1 (%)", "Dev pair micro F1 (%)"]):
            ax.set(title=title, xlabel="Epoch", xticks=list(history.epoch))
        fig.suptitle(
            folder.name
            + (" — SMOKE ONLY, not benchmark" if config["smoke"] else " — full fine-tuning")
        )
        save(fig, folder.name + "_learning_curves")
    # Efficiency figures mix only the same newly measured CPU protocol/version.
    efficiency_path = (
        Path(efficiency_file)
        if efficiency_file
        else ROOT / "metrics/efficiency_cpu_seed42_v1/efficiency.json"
    )
    efficiency = json.loads(efficiency_path.read_text()) if efficiency_path.exists() else []
    efficiency = [r for r in efficiency if r["evaluation_version"] == protocol["version"]]
    if efficiency:
        fig, ax = plt.subplots(figsize=(10, 4))
        xx = np.arange(len(efficiency))
        ax.bar(
            xx - 0.2,
            [r["e2e_batch_median_ms"] for r in efficiency],
            0.4,
            label="End-to-end median batch ms",
        )
        ax.bar(
            xx + 0.2,
            [r["model_batch_median_ms"] for r in efficiency],
            0.4,
            label="Encoded forward median batch ms",
        )
        ax.set(
            xticks=xx,
            xticklabels=[r["model"] for r in efficiency],
            ylabel="Batch milliseconds",
            title="Same CPU, 1 thread, batch 32, warmup + 3 passes",
        )
        ax.legend(fontsize=8)
        plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
        save(fig, "inference_efficiency")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for time in efficiency:
            score = next((r for r in rows if r["model"] == time["model"]), None)
            if score:
                ax.scatter(time["e2e_amortized_ms_per_review"], score["pair_micro_f1"] * 100)
                ax.annotate(
                    time["model"],
                    (time["e2e_amortized_ms_per_review"], score["pair_micro_f1"] * 100),
                    fontsize=8,
                    xytext=(4, 4),
                    textcoords="offset points",
                )
        ax.set(
            xlabel="Measured end-to-end CPU ms/review (amortized)",
            ylabel="Pair micro F1 (%)",
            title="Measured performance–efficiency trade-off\nNo smoke accuracy or external literature scores",
        )
        save(fig, "performance_efficiency_tradeoff")
        write_csv(
            ROOT / "tables/efficiency_cpu.csv",
            [{k: v for k, v in r.items() if k != "hardware"} for r in efficiency],
        )
    headers = [
        "Model",
        "Status",
        "ACD micro F1",
        "SC gold macro F1",
        "Pair micro F1",
        "SC gold accuracy",
    ]
    table = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    latex = [
        r"\begin{tabular}{lrrrr}",
        r"\hline",
        r"Model & ACD $F_1^\mu$ & SC $F_1^M$ & Pair $F_1^\mu$ & SC Acc. \\",
        r"\hline",
    ]
    for r in rows + pending:
        values = [
            f"{r[k] * 100:.2f}" if r.get(k) is not None else "pending"
            for k in ["acd_micro_f1", "sc_gold_macro_f1", "pair_micro_f1", "sc_gold_accuracy"]
        ]
        table.append("| " + " | ".join([r["model"], r["status"], *values]) + " |")
        latex.append(
            r["model"].replace("&", r"\&").replace("_", r"\_") + " & " + " & ".join(values) + r" \\"
        )
    (ROOT / "tables/combined_benchmark.md").write_text("\n".join(table) + "\n")
    (ROOT / "tables/combined_benchmark.tex").write_text(
        "\n".join(latex + [r"\hline", r"\end{tabular}"]) + "\n"
    )
    literature_lines = [
        "| Model | External detection F1 | External pair F1 |",
        "| --- | --- | --- |",
    ] + [f"| {n} | {d:.2f} | {p:.2f} |" for n, d, p in LITERATURE]
    smoke_lines = [
        "| Run | Train/Dev | Batch / length | Updates | Reload verified |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s in smoke:
        if "train" in s:
            smoke_lines.append(
                f"| {s['run']} | {s['train']}/{s['dev']} | {s['batch_size']}/{s['max_length']} | {s['optimizer_updates']} | {s['reload_verified']} |"
            )
    audit = json.loads((ROOT / "experiment1a_audit.json").read_text())
    report = (
        [
            "# Experiment 1B — Controlled Vietnamese Transformer ABSA baselines",
            "",
            "## Status and research objective",
            "",
            "Compare pretrained Vietnamese encoders under one common ABSA head, Train/Dev split, frozen Test population and primary pair Micro-F1. No expensive full Transformer training was launched. Pending entries are not measured scores. Smoke results are excluded from benchmark rankings.",
            "",
            "## Experiment 1A audit",
            "",
            f"Actual checkpoint, optimizer-step, history, split, artifact-manifest and saved-prediction audit passed: {audit['valid']}. All four neural models completed 20 epochs (17,040 Adam steps each); SVM fitted 20 classifiers. Selected epochs: Raw 20, Attention 20, Joint Share 16, Joint w/o Share 1. Existing results and model/application files remain preserved.",
            "",
            "Active protocol: derived Train/Dev has 6,813/973 reviews. Official Dev was recovered separately during 1B and is not substituted; recurrent models use random embeddings, FastText assets missing; Joint dropout differs; one seed; historical selection was Dev ACD macro F1 rather than the new primary metric. Prior Test inspection is disclosed.",
            "",
            "## Dataset protocol and label consistency",
            "",
            f"Common version: {protocol['version']}; **{len(ids):,} retained Test IDs**. Additional exclusions found by audited tokenizers: {len(protocol['additional_exclusions'])}. Audited encoders: {', '.join(protocol['models'])}. Original Experiment 1A IDs and datasets are not modified. Preflight checks both processed text and exact truncated input IDs across Train/Dev and Test. Tokenizer/model revision, max length and preprocessing signature must match before final evaluation. If exclusions grow, a new common manifest and re-scored actual 1A predictions are written; mismatched populations are never merged.",
            "",
            "Canonical aspect order: BATTERY, CAMERA, DESIGN, FEATURES, GENERAL, PERFORMANCE, PRICE, SCREEN, SER&ACC, STORAGE. Positive=0, Negative=1, Neutral=2; absent=-1. Absence is masked out of sentiment loss and is never Neutral. The original ten-category parser ignores OTHERS.",
            "",
            "## Implemented architecture and training",
            "",
            "All baselines use full pretrained encoder fine-tuning, attention-mask mean pooling over non-padding tokens including special tokens, dropout 0.1, one ten-logit ACD head and an aspect-specific 30-logit SC head reshaped to [B,10,3]. ACD loss is mean BCEWithLogits; SC is mean CE over gold-present positions, with differentiable zero for an all-absent batch. Total loss is ACD + configurable weight × SC (default 1). This is our controlled baseline, not a replication of the published downstream heads or distillation system.",
            "",
            "AdamW, LR 2e-5, weight decay 0.01, warmup 10%, linear decay, clipping 1.0; default microbatch 8 × accumulation 2 = effective 16; length 128; seed 42; maximum five epochs, early stopping patience two. Gradient accumulation handles a final partial group. Checkpoints are selected by Dev threshold-optimized pair Micro-F1. The exact 1A global quantile threshold recipe is reused. Test is not opened by the trainer.",
            "",
            "Saved best/last checkpoints contain explicit epoch/config/Dev threshold. Last also preserves AdamW, scheduler, loader-generator and Python/NumPy/Torch/backend RNG states. Resume replays only completed epochs, requires an identical schedule and a NEW directory, and was unit-tested against uninterrupted CPU training. No implicit frozen encoder or LoRA is used.",
            "",
            "## Encoder preprocessing, availability and licenses",
            "",
            "- PhoBERT-base-v2: official VnCoreNLP wseg/tone-normalization pipeline, cached per content and asset hashes. Negation/punctuation/case retained. Real testing found PyJNIus truncates non-BMP emojis; emoji graphemes are now protected by reversible placeholders around segmentation, with round-trip tests. This documented workaround preserves the original emoji. [Official model card](https://huggingface.co/vinai/phobert-base-v2).",
            "- BamiBERT: raw NFC text, its own fast tokenizer; no PhoBERT segmentation. [Official model card](https://huggingface.co/Qualcomm-AI-Research/BamiBERT).",
            "- CafeBERT: raw NFC, its own SentencePiece/XLM-R tokenizer, verified in the full split audit. Encoder weights were not downloaded. [Official model card](https://huggingface.co/uitnlp/CafeBERT).",
            "- GoiBERT-M: optional compact 49.4M encoder, raw text/Bami-family vocabulary; the paper calls it GoiBERT-large. The HF repository is gated, with a custom community license; no optional weights were downloaded or silently substituted. [Official model card](https://huggingface.co/TwoheartsTechnologies/GoiBERT-M).",
            "",
            "Licenses recorded from model cards: PhoBERT AGPL-3.0; BamiBERT BSD-3-Clause-Clear plus Qualcomm Responsible AI License; CafeBERT Apache-2.0; GoiBERT custom Community Model License 1.0. Source revision/card metadata are in configs/. This records source notices, not a legal compatibility opinion. Use the original authors’ citation instructions.",
            "",
            "## Actual smoke verification",
            "",
        ]
        + smoke_lines
        + [
            "",
            "These are bounded full-encoder tests on real disjoint Train/Dev reviews. Verified pretrained loading, tokenization, canonical labels, output dimensions, finite losses, nonzero encoder gradients, actual encoder-weight updates, accumulation, Dev selection, checkpoint saves/reloads and metric compatibility. All are one epoch; none uses Test or supplies a benchmark-quality estimate. CPU tiny-model tests separately verify exact resume and metric edge cases; they are not described as pretrained smoke tests.",
            "",
            "## Hardware and estimated resources",
            "",
            "Native machine: Apple Silicon arm64, 16 GiB unified RAM, PyTorch 2.15.0, Python 3.11.18. Real full-width PhoBERT/BamiBERT MPS smoke tests include microbatch 8, length 128 and gradient checkpointing. Float32 is used; CUDA AMP is not enabled on MPS. CPU is tested; CUDA code is available but no NVIDIA GPU was available. Process peak RSS comes from OS ru_maxrss; MPS allocation fields are current samples, not claimed true GPU peaks. Actual counts/times/checkpoint sizes are saved per run.",
            "",
            "A full-width smoke checkpoint pair consumes approximately 2.0 GiB for PhoBERT and 1.5 GiB for BamiBERT. Keep several GiB of additional free RAM and at least 8–10 GiB free disk for caches, two runs and recovery copies. Full five-epoch time has not been measured; the tiny warmup-heavy smokes cannot establish a reliable full-run wall-time estimate. Expect substantially longer than the smoke duration (hundreds of batches per epoch); inspect the first full epoch for a local estimate. CafeBERT is ~559M parameters: float32 weights/gradients/two Adam states alone are about 8.3 GiB, before activations and framework/serialization buffers. Local full training is guarded; prefer CUDA with microbatch 1 and accumulation 16.",
            "",
            "## Metrics and measured combined results",
            "",
            "All metrics reuse experiment01.metrics. Primary is end-to-end pair Micro-F1; SC gold accuracy is additionally calculated on unmasked sentiment-head decisions at gold-present aspects. ACD micro P/R/F1, ten-aspect macro F1, SC gold macro F1, pair P/R/F1, exact match, per-aspect support and confusion outputs are saved. Values in machine-readable files are fractions; display tables use percentages.",
            "",
            "Rows tagged 1A are re-scored from their actual saved predictions at the common IDs, not new training or externally reported scores. Transformer rows appear only after full runs and final evaluation; smoke scores remain excluded.",
            "",
        ]
        + table
        + [
            "",
            "## Efficiency methodology",
            "",
            "absa/cli/benchmark_absa_efficiency.py measures all requested models on the same CPU, one thread, batch 32 and three passes after warmup. It separates fresh end-to-end preprocessing/tokenization/forward/score conversion from prepared-input forward time. Reports median and p95 batch latency, amortized ms/review and throughput. These are batch percentiles, not per-review percentile claims. Neural precision is float32; libsvm retains its native float64 arithmetic. Other-device Transformer evaluation times are tagged separately and are not merged with CPU measurements. Literature L40S/8-thread CPU timings are not compared numerically with ours.",
            "",
            "## External literature — separate from measured results",
            "",
        ]
        + literature_lines
        + [
            "",
            f"Values were checked in the [GoiBERT repository]({LITERATURE_SOURCE}); see the [paper](https://arxiv.org/abs/2610.30067) and [BamiBERT paper](https://arxiv.org/abs/2607.02259). Source metric/data code and paper config were also retrieved and hashed. They confirm official 7786/1112/2224 splits, distinct absence/Neutral labels, 11-slot detection including OTHERS, and pair micro-F1 over ten polarity slots. The source uses first-token dense/tanh, per-slot CE, longer training and, for GoiBERT, distillation/LLRD; our masked-mean BCE+masked-CE heads differ. These external values are not our results and do not support an outperforming-SOTA claim.",
            "",
            "## Failures, fixes and remaining limitations",
            "",
            "Initial PhoBERT access required HF terminal authentication and model access approval; access was then verified and real pretrained smoke tests completed. Downloads initially stalled; verified HTTP ranges recovered the exact upstream LFS SHA256. No credentials are stored in experiment artifacts. CafeBERT tokenizer exposed a SentencePiece 0.2.3 / Protobuf 6 incompatibility; the tested dependencies pin SentencePiece 0.2.1 with Protobuf <7. Available download/setup logs are preserved under logs/; resolved preflight errors are summarized here, not reconstructed as training logs.",
            "",
            "Remaining: no full Transformer training or final Transformer Test score yet; CafeBERT encoder/CUDA hardware not smoke-tested; optional GoiBERT weights/access not tested; original FastText initialization missing; official Dev is recovered but intentionally outside the frozen active protocol; results from one seed and different historical checkpoint criteria require cautious interpretation. No old models were retrained, and no Git commit/push was made. Split checks concern supervised task data; the encoders’ generic pretraining corpora were not independently decontaminated.",
            "",
            "## Exact execution and recovery",
            "",
            "See README.md for copy-paste commands for every encoder, MPS/CUDA profiles, sequential caffeinate execution, checkpoint recovery, frozen-ID final evaluation and report regeneration. Do not rerun successful full experiments into the same directory. Full training is a manual step.",
            "",
            "Recommended next steps: run PhoBERT then BamiBERT using the prepared script; inspect Dev histories and choose all hyperparameters on Dev; evaluate best.pt only after choices are frozen; run identical CPU efficiency measurements when adding Transformer points; then consider CafeBERT on CUDA and multiple matched seeds.",
            "",
        ]
    )
    estimate_path = ROOT / "resource_estimates.json"
    if estimate_path.exists():
        estimates = json.loads(estimate_path.read_text())
        report += [
            "",
            "## Rough compute projection (not measured full runs)",
            "",
            "For planning only, resource_estimates.json scales the measured batch-8/length-128 smoke Train+Dev epoch by 974 full Train+Dev batches / 5 smoke batches and five epochs. This warmup-heavy linear model does not predict checkpoint I/O, startup, thermal effects or early stopping. It is not a measured training duration.",
            "",
        ]
        for estimate in estimates:
            report.append(
                f"- {estimate['model']}: approximately {estimate['rough_linear_training_and_dev_minutes']:.1f} minutes of projected Train+Dev computation for five epochs under those assumptions."
            )
        report += ["", "Use the first actual full epoch to replace this rough projection.", ""]
    official_path = ROOT / "configs/official_dataset_reference.json"
    if official_path.exists():
        report += [
            "",
            "## Recovered official dataset reference — not an active split change",
            "",
            "The [official UIT-ViSFD archive](https://github.com/LuongPhan/UIT-ViSFD) was retrieved as a separate reference. It contains Train 7,786, Dev 1,112 and Test 2,224. All three raw hashes match the GoiBERT data checksum manifest. Official Train/Test comments and labels match the active source rows in order, although file-byte hashes differ. Cached files are under cache/official_dataset_reference/; configs/official_dataset_reference.json records provenance.",
            "",
            "Experiment 1B still uses the same 6,813/973 derived split and 2,217 common Test IDs as 1A. Switching to the recovered Dev would change training membership/protocol and requires a separate versioned experiment and fair baseline retraining, not an automatic replacement here.",
            "",
        ]
    (ROOT / "EXPERIMENT_REPORT.md").write_text("\n".join(report))
    write_json(
        ROOT / "report_generation.json",
        dict(
            protocol=str(path),
            protocol_sha256=sha256(path),
            measured_models=len(rows),
            pending_models=[r["model"] for r in pending],
            smoke_not_in_benchmark=True,
        ),
    )
    print(
        "Generated report:",
        ROOT / "EXPERIMENT_REPORT.md",
        "measured",
        len(rows),
        "pending",
        len(pending),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--efficiency", type=Path)
    args = parser.parse_args()
    generate(args.protocol, args.efficiency)
