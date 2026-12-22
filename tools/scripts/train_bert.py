"""Train your assigned BERT with the shared augmented-data recipe."""

import argparse
import codecs
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from time import time_ns

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from verify_baseline_code import DEFAULT_MANIFEST, verify  # noqa: E402

from absa.transformer_absa.config import (  # noqa: E402
    DEFAULT_DATA_MANIFEST,
    DEFAULT_DEV,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_PATIENCE,
    DEFAULT_RUN_TAG,
    DEFAULT_TRAIN,
    SHARED_MODELS,
)
from absa.transformer_absa.data import validate_data_manifest  # noqa: E402


def parser_for_training():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=SHARED_MODELS)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    parser.add_argument("--run-tag", default=DEFAULT_RUN_TAG)
    parser.add_argument("--output-root", type=Path, default=Path("experiments/exp01b_sota/runs"))
    parser.add_argument("--resume", type=Path, help="Resume matching last.pt into a new --run-tag")
    parser.add_argument("--skip-setup", action="store_true", help="Use existing VnCoreNLP assets")
    parser.add_argument(
        "--dry-run", action="store_true", help="Verify inputs and print commands only"
    )
    return parser


def output_for(args):
    root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    output = root / f"{args.model}_{args.run_tag}_seed{args.seed}"
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Run already exists; choose a new --run-tag: {output}")
    return output


def commands_for(args, output, audit_output):
    shared = [
        "--train",
        str(ROOT / DEFAULT_TRAIN),
        "--dev",
        str(ROOT / DEFAULT_DEV),
        "--data-manifest",
        str(ROOT / DEFAULT_DATA_MANIFEST),
        "--max-length",
        str(args.max_length),
    ]
    commands = []
    if args.model == "phobert" and not args.skip_setup:
        commands.append([sys.executable, "-m", "absa.cli.setup_transformers", "--segmenter"])
    commands.append(
        [
            sys.executable,
            "-m",
            "absa.cli.audit_transformer_training",
            "--models",
            args.model,
            *shared,
            "--output",
            str(audit_output),
        ]
    )
    train = [
        sys.executable,
        "-u",
        "-m",
        "absa",
        "train-transformer",
        "--model-name",
        args.model,
        *shared,
        "--output",
        str(output),
        "--epochs",
        str(args.epochs),
        "--learning-rate",
        str(args.learning_rate),
        "--patience",
        str(args.patience),
        "--batch-size",
        str(args.batch_size),
        "--gradient-accumulation-steps",
        str(args.gradient_accumulation_steps),
        "--seed",
        str(args.seed),
        "--device",
        args.device,
        "--precision",
        args.precision,
        "--weight-decay",
        "0.01",
        "--warmup-ratio",
        "0.1",
        "--dropout",
        "0.1",
        "--clip-norm",
        "1",
        "--sentiment-loss-weight",
        "1",
        "--gradient-checkpointing",
        "--preserve-resume-pair",
    ]
    if args.resume:
        resume = args.resume if args.resume.is_absolute() else ROOT / args.resume
        if not resume.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
        train.extend(["--resume", str(resume)])
    commands.append(train)
    return commands


def run_logged(command, stream, env):
    print(shlex.join(command), flush=True)
    stream.write(shlex.join(command) + "\n")
    stream.flush()
    with subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ) as process:
        # Text-mode pipes normalize tqdm's carriage returns into newlines.
        # Read available bytes without waiting for a whole line or full buffer.
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        for chunk in iter(lambda: process.stdout.read1(8192), b""):
            text = decoder.decode(chunk)
            sys.stdout.write(text)
            sys.stdout.flush()
            stream.write(text)
            stream.flush()
        tail = decoder.decode(b"", final=True)
        if tail:
            sys.stdout.write(tail)
            sys.stdout.flush()
            stream.write(tail)
            stream.flush()
        code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, command)


def main():
    parser = parser_for_training()
    args = parser.parse_args()
    if (
        min(args.epochs, args.batch_size, args.gradient_accumulation_steps) < 1
        or args.max_length < 4
        or args.patience < 0
        or not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0
        or not 0 <= args.seed < 2**32
    ):
        parser.error("Invalid epochs, batches, length, patience, learning rate or seed")
    if args.precision == "fp16" and args.device != "cuda":
        parser.error("For fp16 explicitly select --device cuda; otherwise use fp32")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_tag):
        parser.error("Use letters, digits, underscores or hyphens for --run-tag")
    try:
        verify(DEFAULT_MANIFEST)
        identity = validate_data_manifest(
            ROOT / DEFAULT_TRAIN, ROOT / DEFAULT_DEV, ROOT / DEFAULT_DATA_MANIFEST
        )
        output = output_for(args)
        logs = ROOT / "experiments/exp01b_sota/logs"
        log_id = f"{args.model}_{args.run_tag}_seed{args.seed}_{time_ns()}"
        commands = commands_for(args, output, logs / f"{log_id}_inputs.json")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    print(
        f"{args.model}: {identity['dataset_id']}; "
        f"Train={identity['split_hashes']['train']['rows']}, "
        f"Dev={identity['split_hashes']['dev']['rows']}; "
        f"LR={args.learning_rate:g}; epochs<={args.epochs}; patience={args.patience}; "
        "selection=Dev pair micro F1.",
        flush=True,
    )
    if args.dry_run:
        for command in commands:
            print(shlex.join(command))
        return
    if args.model == "phobert":
        java = shutil.which("java")
        if not java:
            parser.exit(
                1, "PhoBERT needs Java for VnCoreNLP. Install a JDK and check java -version.\n"
            )
        subprocess.run([java, "-version"], check=True)
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    with (logs / f"{log_id}.log").open("x", encoding="utf-8") as stream:
        for command in commands:
            run_logged(command, stream, env)
    print(f"Completed {args.model}. Send the entire run directory: {output}")


if __name__ == "__main__":
    main()
