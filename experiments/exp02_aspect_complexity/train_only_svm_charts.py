"""Separate, correctly labelled figures for the Train-only SVM replacement comparison."""

import os

import numpy as np
import pandas as pd

from experiments.exp02_aspect_complexity.evaluation import METRICS
from experiments.exp02_aspect_complexity.plot_lines import STYLES, TITLES


def render_charts(output, rows, changes, protocol):
    os.environ["MPLCONFIGDIR"] = str(output / ".matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    serif = "Times New Roman" if "Times New Roman" in fonts else "DejaVu Serif"
    plt.rcParams.update({"font.size": 12, "svg.fonttype": "none"})
    destination = output / "charts"
    destination.mkdir()
    frame = pd.DataFrame(rows)
    order = list(frame.model_id.unique())
    x = np.arange(3)
    labels = [
        f"A: Single aspect\n(n={protocol['group_counts']['A']})",
        f"B: Multiple aspects\nSame sentiment (n={protocol['group_counts']['B']})",
        f"C: Multiple aspects\nDifferent sentiments (n={protocol['group_counts']['C']})",
    ]
    finite = frame[[f"{m}_pct" for m in METRICS]].to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    lower = max(0, int(np.floor((finite.min() - 3) / 10)) * 10) if finite.size else 0

    def save(fig, filename, background):
        for extension in ("png", "svg"):
            fig.savefig(destination / f"{filename}.{extension}", dpi=300, facecolor=background)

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
                for model_id in order:
                    name, dark_color, light_color, marker, line_style = STYLES[model_id]
                    if model_id == "svm":
                        name = "SVM (Train only)"
                    selected = (
                        frame[frame.model_id == model_id].set_index("group").loc[["A", "B", "C"]]
                    )
                    ax.plot(
                        x,
                        selected[f"{metric}_pct"].to_numpy(dtype=float),
                        color=dark_color if dark else light_color,
                        label=name,
                        linewidth=2.25,
                        marker=marker,
                        markersize=8.2,
                        linestyle=line_style,
                        markeredgecolor=background,
                        markeredgewidth=0.9,
                    )
                ax.set_xlim(-0.1, 2.1)
                ax.set_ylim(lower, 100)
                ax.set_yticks(np.arange(lower, 101, 10))
                ax.set_xticks(x, labels)
                ax.get_xticklabels()[0].set_ha("left")
                ax.get_xticklabels()[-1].set_ha("right")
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
                    f"{title}  |  Existing Train-only SVM; six other models unchanged",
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
                    "Same Test groups; saved SVC.predict decisions; no retraining or Test threshold tuning.\n"
                    "Original neural training membership unverified; model training allocations differ."
                )
                fig.text(0.085, 0.035, note, fontsize=9.1, color=secondary, linespacing=1.6)
                fig.subplots_adjust(left=0.09, right=0.96, bottom=0.30, top=0.83)
                save(fig, f"{metric}_{theme}", background)
                if metric == "pair_micro_f1" and dark:
                    fig.savefig(
                        destination / "pair_micro_f1_dark_preview.png",
                        dpi=140,
                        facecolor=background,
                    )
                plt.close(fig)

    overall = next(r for r in changes if r["group"] == "overall")
    with plt.rc_context({"font.family": serif}):
        fig, ax = plt.subplots(figsize=(10, 6.5))
        width = 0.33
        for offset, variant, color, label in [
            (-width / 2, "original", "#9A9A9A", "Original SVM (contaminated diagnostic)"),
            (width / 2, "train_only", "#285577", "Existing Train-only SVM"),
        ]:
            vals = [overall[f"{m}_{variant}_pct"] for m in METRICS]
            bars = ax.bar(x + offset, vals, width, color=color, label=label, zorder=3)
            ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=11)
        ax.set_xticks(x, TITLES)
        ax.set_ylim(0, 108)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.set_ylabel("F1 (%)")
        ax.set_title(
            f"Original and Train-only SVM on the same {protocol['common_test_samples']:,} Test reviews",
            fontsize=14,
        )
        ax.grid(axis="y", alpha=0.2, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), frameon=False, fontsize=10)
        fig.text(
            0.1,
            0.025,
            "Different saved SVM variants; the gap does not isolate the effect of leakage alone.",
            fontsize=9,
        )
        fig.subplots_adjust(left=0.1, right=0.97, top=0.9, bottom=0.22)
        save(fig, "svm_original_vs_train_only_overall", "white")
        plt.close(fig)
