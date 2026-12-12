"""Line charts of measured Experiment 2 results, with dark and report themes."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.exp02_aspect_complexity.evaluation import METRICS, read_json, sha256, verify_files
from experiments.exp02_aspect_complexity.run import BASE, ROOT, output_directory

STYLES = {
    "svm": ("SVM*", "#B9C1CC", "#666666", "X", "--"),
    "lstm_raw": ("LSTM Raw", "#4C9AFF", "#2866AD", "o", "-"),
    "lstm_attention": ("LSTM + Attention", "#B39DDB", "#8F56A0", "v", "-"),
    "joint_model_share": ("Joint Model Share", "#56B870", "#3B8A50", "s", "-"),
    "joint_model_w_o_share": ("Joint Model w/o Share", "#47C6C8", "#168E93", "D", "-"),
    "phobert": ("PhoBERT", "#F08247", "#D65B28", "^", "-"),
    "bamibert": ("BAmBERT", "#E9BC45", "#B08A0D", "P", "-"),
}
TITLES = ("ACD Micro F1", "SC Gold F1", "PAIR Micro F1")


def render(results, requested):
    output = output_directory(ROOT, requested)
    required = ["validation.json", "source_manifest.json", "group_counts.csv", "group_metrics.csv"]
    before = {name: sha256(results / name) for name in required}
    status = read_json(results / "validation.json")
    if status["status"] != "complete" or not status["experiment1_inputs_unchanged"]:
        raise ValueError("Expected a completed and validated Experiment 2 run")
    manifest = read_json(results / "source_manifest.json")
    verify_files(ROOT, manifest["frozen_files"])
    frame = pd.read_csv(results / "group_metrics.csv")
    counts = pd.read_csv(results / "group_counts.csv").set_index("group")
    expected_ids = [model["id"] for model in manifest["models"]]
    if set(expected_ids) != set(STYLES) or set(frame.model_id) != set(expected_ids):
        raise ValueError("Expected the seven models from the frozen Experiment 1 comparison")
    if len(frame) != 21 or frame.duplicated(["model_id", "group"]).any():
        raise ValueError("Expected exactly one row per model and group")
    for group in ("A", "B", "C"):
        if not (frame[frame.group == group].samples == counts.loc[group, "samples"]).all():
            raise ValueError("Group sizes differ between result files")
    values = frame[[f"{m}_pct" for m in METRICS]].to_numpy()
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 100):
        raise ValueError("These figures require measured, nonempty group scores in 0..100")
    output.mkdir(parents=True)
    os.environ["MPLCONFIGDIR"] = str(output / ".matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    serif = "Times New Roman" if "Times New Roman" in fonts else "DejaVu Serif"
    plt.rcParams.update({"svg.fonttype": "none", "font.size": 12})
    x = np.arange(3)
    labels = [
        f"A: Single aspect\n(n={int(counts.loc['A', 'samples'])})",
        f"B: Multiple aspects\nSame sentiment (n={int(counts.loc['B', 'samples'])})",
        f"C: Multiple aspects\nDifferent sentiments (n={int(counts.loc['C', 'samples'])})",
    ]
    saved = []
    for theme in ("dark", "academic"):
        dark = theme == "dark"
        background = "#1C1C1E" if dark else "white"
        foreground = "#ECECEF" if dark else "#222222"
        secondary = "#B7B7BF" if dark else "#555555"
        grid = "#424249" if dark else "#D8D8D8"
        with plt.rc_context({"font.family": "DejaVu Sans" if dark else serif}):
            for metric, title in zip(METRICS, TITLES):
                fig, ax = plt.subplots(figsize=(13.2, 7.8), facecolor=background)
                ax.set_facecolor(background)
                for model_id in expected_ids:
                    name, dark_color, light_color, marker, line_style = STYLES[model_id]
                    selected = (
                        frame[frame.model_id == model_id].set_index("group").loc[["A", "B", "C"]]
                    )
                    ax.plot(
                        x,
                        selected[f"{metric}_pct"].to_numpy(),
                        color=dark_color if dark else light_color,
                        label=name,
                        linewidth=2.25,
                        marker=marker,
                        markersize=8.2,
                        markeredgecolor=background,
                        markeredgewidth=0.9,
                        linestyle=line_style,
                    )
                ax.set_xlim(-0.1, 2.1)
                # Keep the same visible F1 scale across all three metrics and both themes.
                ax.set_ylim(50, 100)
                ax.set_yticks(np.arange(50, 101, 10))
                ax.set_xticks(x, labels)
                ticks = ax.get_xticklabels()
                ticks[0].set_ha("left")
                ticks[-1].set_ha("right")
                ax.set_ylabel(f"{title} (%)", color=foreground, labelpad=12)
                ax.tick_params(colors=secondary, length=0, pad=10)
                ax.grid(axis="y", color=grid, linestyle=(0, (4, 4)), linewidth=0.8, alpha=0.7)
                ax.set_axisbelow(True)
                for spine in ax.spines.values():
                    spine.set_visible(False)
                fig.text(
                    0.085,
                    0.94,
                    "Performance across Aspect-Complexity Groups",
                    fontsize=21,
                    color=foreground,
                    weight="bold" if dark else "normal",
                )
                fig.text(
                    0.085,
                    0.892,
                    f"{title}  |  UIT-ViSFD  |  Measured Experiment 2 results",
                    fontsize=12,
                    color=secondary,
                )
                legend = fig.legend(
                    *ax.get_legend_handles_labels(),
                    loc="lower center",
                    bbox_to_anchor=(0.52, 0.105),
                    frameon=False,
                    ncol=4,
                    fontsize=10.5,
                    columnspacing=1.8,
                    handlelength=2.3,
                )
                for text in legend.get_texts():
                    text.set_color(foreground)
                note = (
                    "Gold-defined groups; original Experiment 1 preprocessing, checkpoints and thresholds.\n"
                    "* SVM: known Train/Test contamination. Original neural training membership is unverified."
                )
                fig.text(0.085, 0.035, note, fontsize=9.1, color=secondary, linespacing=1.6)
                fig.subplots_adjust(left=0.09, right=0.96, bottom=0.30, top=0.83)
                for extension in ("png", "svg"):
                    name = f"{metric}_{theme}.{extension}"
                    fig.savefig(output / name, dpi=300, facecolor=background)
                    saved.append(name)
                if metric == "pair_micro_f1" and dark:
                    fig.savefig(
                        output / "pair_micro_f1_dark_preview.png", dpi=140, facecolor=background
                    )
                plt.close(fig)
    frame.to_csv(output / "line_chart_values.csv", index=False)
    if any(sha256(results / name) != digest for name, digest in before.items()):
        raise RuntimeError("The source Experiment 2 results changed during plotting")
    provenance = dict(
        source_run=str(results.relative_to(ROOT)),
        source_hashes=before,
        created_utc=datetime.now(timezone.utc).isoformat(),
        data="Exact measured group_metrics.csv; all seven models, no smoothing or invented points",
        x_axis="Gold-defined categorical groups A/B/C; connecting lines are visual guides",
        y_axis="F1 (%) from 50 to 100, same scale for every figure",
        source_results_unchanged=True,
        artifacts=saved,
        plot_script_sha256=sha256(Path(__file__)),
    )
    (output / "plot_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Saved 6 line charts (PNG + SVG): {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=BASE / "results/run_01")
    parser.add_argument(
        "--output",
        type=Path,
        default=BASE
        / "results"
        / datetime.now(timezone.utc).strftime("line_charts_%Y%m%dT%H%M%S%fZ"),
    )
    args = parser.parse_args()
    render(ROOT / args.results, args.output)


if __name__ == "__main__":
    main()
