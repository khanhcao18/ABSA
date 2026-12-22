"""Train either person's baseline group using the verified shared inputs."""

import argparse
import math
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from verify_baseline_code import DEFAULT_MANIFEST, verify  # noqa: E402

GROUPS = {
    "mine": [("SVM", "svm"), ("LSTM Raw", "lstm_raw"), ("LSTM + Attention", "lstm_attention")],
    "joint": [
        ("Joint Model Share", "joint_share"),
        ("Joint Model w/o Share", "joint_without_share"),
    ],
}


def commands_for(args):
    train = ROOT / "experiments/splits/augmented_v1/train.csv"
    dev = ROOT / "experiments/splits/augmented_v1/dev.csv"
    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    commands = []
    for name, slug in GROUPS[args.group]:
        output = output_root / f"{slug}_{args.run_tag}_seed{args.seed}"
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise FileExistsError(f"Run already exists; select a new --run-tag: {output}")
        command = [sys.executable, "-m", "absa", "train-svm" if name == "SVM" else "train-neural"]
        command += [
            "--train",
            str(train),
            "--dev",
            str(dev),
            "--output",
            str(output),
            "--seed",
            str(args.seed),
        ]
        if name == "SVM":
            command += ["--jobs", str(args.jobs)]
            if args.probability:
                command.append("--probability")
        else:
            command += [
                "--model",
                name,
                "--random-embeddings",
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--learning-rate",
                str(args.learning_rate),
                "--device",
                args.device,
            ]
            if args.allow_nondeterministic:
                command.append("--allow-nondeterministic")
        commands.append((name, command))
    return commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group",
        choices=GROUPS,
        required=True,
        help="mine: SVM + two LSTMs; joint: two Joint variants",
    )
    parser.add_argument("--device", choices=["cpu", "auto", "mps", "cuda"], default="cpu")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--probability",
        action="store_true",
        help="Enable Train-only probability estimation for SVM",
    )
    parser.add_argument("--allow-nondeterministic", action="store_true")
    parser.add_argument("--output-root", type=Path, default=Path("experiments/runs"))
    parser.add_argument("--run-tag", default="augmented_v1_padding_v2")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify shared files and show commands without starting training",
    )
    args = parser.parse_args()
    if (
        min(args.epochs, args.batch_size, args.jobs) < 1
        or not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0
        or not 0 <= args.seed < 2**32
    ):
        parser.error("Epochs, batch size, jobs and learning rate must be positive.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_tag):
        parser.error("Use letters, digits, underscores or hyphens for --run-tag.")
    try:
        manifest = verify(DEFAULT_MANIFEST)
        if manifest["padding_semantics"] != "masked-v2":
            raise ValueError("This launcher requires the masked-v2 shared release.")
        commands = commands_for(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    env = dict(os.environ)
    # A personal environment override must not silently select another tokenizer
    # when the two people use this shared training entry point.
    env["ABSA_TOKENIZER_PATH"] = str(ROOT / "data/tokenizers/bkai-vietnamese-bi-encoder")
    for name, command in commands:
        print(f"{name}: {shlex.join(command)}", flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
