"""Plot actual saved epoch logs; SVM fitting is not represented as artificial epochs."""

import argparse
import json
import os
from pathlib import Path

from absa.paths import ROOT

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator


def plot_runs(runs, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    combined, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")
    paths = []
    any_smoke = False
    for run in runs:
        run = Path(run)
        config = json.loads((run / "config.json").read_text())
        any_smoke = any_smoke or config.get("smoke", False)
        history = pd.read_csv(run / "history.csv")
        required = ["epoch", "train_loss", "val_loss", "val_acd_f1", "val_sc_f1"]
        if history.empty or history[required].isna().any().any():
            raise ValueError(f"{run}: no complete, finite epoch records to plot.")
        label = f"{config['model']} / seed {config['seed']}"
        fig, local = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")
        local[0].plot(history.epoch, history.train_loss, label="Train", marker="o")
        local[0].plot(history.epoch, history.val_loss, label="Dev", marker="o")
        local[0].set(ylabel="Loss (sum of per-aspect means)", title="Training and development loss")
        local[1].plot(history.epoch, history.val_acd_f1, marker="o")
        local[1].set(ylabel="Per-aspect positive macro F1 (%)", title="Development ACD F1")
        local[2].plot(history.epoch, history.val_sc_f1, marker="o")
        local[2].set(ylabel="End-to-end three-polarity macro F1 (%)", title="Development SC F1")
        for ax in local:
            ax.set_xlabel("Epoch")
            ax.grid(alpha=0.25)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        local[1].set_ylim(0, 100)
        local[2].set_ylim(0, 100)
        local[0].legend()
        fig.suptitle(label + (" — smoke test" if config.get("smoke") else ""))
        for suffix in ("png", "svg"):
            path = output / f"{run.name}_curves.{suffix}"
            fig.savefig(path, dpi=160)
            paths.append(str(path))
        plt.close(fig)
        for ax, column in zip(axes, ["val_loss", "val_acd_f1", "val_sc_f1"], strict=True):
            ax.plot(history.epoch, history[column], label=label, marker="o")
    for ax, title in zip(
        axes, ["Development loss", "Development ACD F1 (%)", "Development SC F1 (%)"], strict=True
    ):
        ax.set(title=title, xlabel="Epoch")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].set(ylabel="Per-aspect positive macro F1 (%)", ylim=(0, 100))
    axes[2].set(ylabel="End-to-end three-polarity macro F1 (%)", ylim=(0, 100))
    combined.suptitle(
        "SMOKE TEST — two real epochs, reduced-width models; not benchmark results"
        if any_smoke
        else "Convergence comparison — actual epoch logs; compare only matched data/protocol"
    )
    for suffix in ("png", "svg"):
        path = output / f"convergence_comparison.{suffix}"
        combined.savefig(path, dpi=160)
        paths.append(str(path))
    plt.close(combined)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print("\n".join(plot_runs(args.runs, args.output)))


if __name__ == "__main__":
    main()
