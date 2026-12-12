"""Academic static figures and an evidence-based report from measured results only."""

import os

import numpy as np
import pandas as pd

from experiments.exp02_aspect_complexity.evaluation import GROUPS, METRICS

TITLES = ("ACD Micro F1", "SC Gold F1", "PAIR Micro F1")
COLORS = ("#285577", "#458B87", "#C48D37")
FOOTNOTE = (
    "Frozen Experiment 1 Test predictions; no retraining or Test threshold tuning.\n"
    "SVM*: known Train/Test contamination; original neural training membership unverified."
)


def charts(output, counts, rows, drops):
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    fonts = {font.name for font in font_manager.fontManager.ttflist}
    font = "Times New Roman" if "Times New Roman" in fonts else "DejaVu Serif"
    plt.rcParams.update(
        {
            "font.family": font,
            "font.size": 11,
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    destination = output / "charts"
    destination.mkdir()
    saved = []

    def save(fig, name):
        for extension in ("png", "svg"):
            filename = f"{name}.{extension}"
            fig.savefig(destination / filename, dpi=300)
            saved.append(filename)
        plt.close(fig)

    def bars(ax, positions, values, width, color, label, suffix=""):
        valid = np.isfinite(values)
        rects = ax.bar(
            positions[valid],
            values[valid],
            width,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
        ax.bar_label(
            rects,
            labels=[f"{v:.1f}{suffix}" for v in values[valid]],
            padding=3,
            fontsize=8,
            rotation=90,
        )
        for pos in positions[~valid]:
            ax.text(pos, 2, "N/A", rotation=90, ha="center", fontsize=8)

    count_frame = pd.DataFrame(counts).set_index("group")
    fig, ax = plt.subplots(figsize=(9, 5.8))
    values = [count_frame.loc[g, "samples"] for g in GROUPS]
    rects = ax.bar(list(GROUPS), values, color=COLORS, width=0.55, zorder=3)
    ax.bar_label(rects, padding=4, fontsize=12)
    ax.set_ylim(0, max(max(values) * 1.16, 1))
    ax.set_ylabel("Number of reviews")
    ax.set_xticks(
        range(3),
        [
            "A: Single aspect",
            "B: Multiple aspects\nSame sentiment",
            "C: Multiple aspects\nDifferent sentiments",
        ],
    )
    ax.set_title("Gold aspect-complexity distribution")
    ax.grid(axis="y", alpha=0.18, zorder=0)
    total = int(count_frame.samples.sum())
    excluded = int(count_frame.loc["excluded", "samples"])
    fig.text(
        0.12,
        0.025,
        f"Common Test: n={total:,}; no supported gold aspect: n={excluded} (excluded).",
        fontsize=10,
    )
    fig.subplots_adjust(bottom=0.19, top=0.89, left=0.12, right=0.97)
    save(fig, "group_counts")

    frame = pd.DataFrame(rows)
    model_ids = list(frame.model_id.unique())
    names = [frame[frame.model_id == m].iloc[0].model for m in model_ids]
    short = {
        "SVM": "SVM*",
        "LSTM Raw": "LSTM\nRaw",
        "LSTM + Attention": "LSTM +\nAttention",
        "Joint Model Share": "Joint\nShared",
        "Joint Model w/o Share": "Joint\nSeparate",
    }
    names = [short.get(n, n) for n in names]
    x = np.arange(len(model_ids))
    width = 0.24
    for metric, title in zip(METRICS, TITLES):
        fig, ax = plt.subplots(figsize=(13, 7))
        for j, (group, description) in enumerate(GROUPS.items()):
            subset = frame[frame.group == group].set_index("model_id").loc[model_ids]
            vals = subset[f"{metric}_pct"].to_numpy(dtype=float)
            bars(
                ax,
                x + (j - 1) * width,
                vals,
                width,
                COLORS[j],
                f"{group}: {description} (n={int(count_frame.loc[group, 'samples'])})",
            )
        ax.set_xticks(x, names)
        ax.set_ylim(0, 110)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.set_ylabel("F1 (%)")
        ax.set_title(f"{title} by gold aspect complexity")
        ax.grid(axis="y", alpha=0.18, zorder=0)
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False, ncol=1, fontsize=10
        )
        fig.text(0.08, 0.025, FOOTNOTE, fontsize=9)
        fig.subplots_adjust(bottom=0.32, top=0.9, left=0.08, right=0.98)
        save(fig, f"{metric}_by_group")

    drop_frame = pd.DataFrame(drops).set_index("model_id").loc[model_ids]
    fig, ax = plt.subplots(figsize=(13, 7))
    all_values = []
    for j, (metric, title) in enumerate(zip(METRICS, TITLES)):
        vals = drop_frame[f"{metric}_drop_pp"].to_numpy(dtype=float)
        all_values.extend(vals[np.isfinite(vals)])
        bars(ax, x + (j - 1) * width, vals, width, COLORS[j], title)
    minimum = min([0, *all_values])
    maximum = max([0, *all_values])
    pad = max((maximum - minimum) * 0.3, 5)
    ax.set_ylim(minimum - pad, maximum + pad)
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_xticks(x, names)
    ax.set_ylabel("F1 drop A − C (percentage points)")
    ax.set_title("Performance change from single aspects to mixed sentiments")
    ax.grid(axis="y", alpha=0.18, zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False)
    fig.text(0.08, 0.055, "Positive = lower F1 in C; negative = higher F1 in C.", fontsize=10)
    fig.text(0.08, 0.008, FOOTNOTE, fontsize=9)
    fig.subplots_adjust(bottom=0.27, top=0.9, left=0.08, right=0.98)
    save(fig, "performance_drop_A_to_C")
    return saved


def markdown_table(headers, rows):
    def cell(value):
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            return "N/A"
        return str(value).replace("|", "\\|")

    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(cell(v) for v in row) + " |" for row in rows)
    return "\n".join(lines)


def display(value):
    return f"{value:.2f}" if pd.notna(value) else "N/A"


def report(output, counts, rows, drops, protocol):
    count_table = markdown_table(
        [
            "Group",
            "Definition",
            "Reviews",
            "% of common Test",
            "Positive pairs",
            "Negative pairs",
            "Neutral pairs",
        ],
        [
            [
                r["group"],
                r["description"],
                r["samples"],
                display(r["pct_common_test"]),
                r["positive_pairs"],
                r["negative_pairs"],
                r["neutral_pairs"],
            ]
            for r in counts
        ],
    )
    metrics_table = markdown_table(
        ["Model", "Group", "n", *TITLES],
        [
            [r["model"], r["group"], r["samples"], *[display(r[f"{m}_pct"]) for m in METRICS]]
            for r in rows
        ],
    )
    drops_table = markdown_table(
        ["Model", "ACD drop (pp)", "SC Gold drop (pp)", "PAIR drop (pp)"],
        [[r["model"], *[display(r[f"{m}_drop_pp"]) for m in METRICS]] for r in drops],
    )
    text = (
        f"""# Experiment 2: Impact of Aspect Complexity on Model Performance

## Population and protocol

{protocol["population"]}

Raw Test: {protocol["raw_test_samples"]:,} reviews. The frozen Experiment 1 common Test has
{protocol["common_test_samples"]:,} reviews; {protocol["previously_excluded_samples"]} reviews were
already excluded by Experiment 1. Of the common Test, {protocol["no_supported_aspect_samples"]} have
no supported gold aspect (including OTHERS-only) and are reported separately.
The three disjoint groups contain {protocol["eligible_samples"]:,} reviews in total.
Grouping uses distinct supported gold aspects and their gold sentiments, never predictions.

Every score is re-computed from the exact archived Experiment 1 per-review predictions.
This preserves each model's original preprocessing, checkpoint and decision rule. No inference,
training, sampling or threshold search is performed. All seven overall scores are reproduced
before stratification, with absolute tolerance 1e-12 on the 0..1 scale. Hashes, gold labels,
row positions, available sample IDs and saved numeric threshold decisions are validated.
Legacy predictions have no sample IDs; their identity is established using the frozen CSV hash,
full gold arrays, ordered common-Test row positions, and the retained raw-row identity manifest.

{count_table}

## Metrics by group

Scores below are percentages (0–100). ACD and PAIR are pooled micro F1, not the mean of
per-aspect or per-review F1. SC Gold is macro F1 over Positive, Negative and Neutral on gold
aspects using the **raw sentiment decisions before ACD masking**, with fixed labels [0,1,2]
and zero_division=0, exactly as in Experiment 1. Unresolved SVM sentiments (-1) are not Neutral.
Empty groups have N/A metrics. Per-aspect and per-sentiment support is exported for interpretation.
The overall scores include the no-aspect reviews to reproduce Experiment 1; they are not an
average of the group F1 values.

{metrics_table}

## A-to-C performance drop

Drop = F1(A) − F1(C), in **percentage points**. Negative values mean improved performance in C.
The CSV also reports signed relative drops, (A−C)/A × 100; relative drop is N/A when A=0.

{drops_table}

## Interpretation limits

"""
        + "\n\n".join(protocol["limitations"])
        + """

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
"""
    )
    (output / "REPORT.md").write_text(text, encoding="utf-8")
