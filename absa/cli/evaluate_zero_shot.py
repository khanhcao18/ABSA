"""Evaluate unchanged PhoBERT/BamiBERT with a fixed zero-shot ABSA cosine decoder."""

import argparse
from pathlib import Path

from transformer_absa.common import ROOT
from transformer_absa.zero_shot import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", choices=["phobert", "bamibert"], required=True)
    parser.add_argument("--data", type=Path, default=Path("experiments/exp01_main/clean_test.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Diagnostic subset only; not a full Test result")
    parser.add_argument("--hf-cache", default=str(ROOT / "cache/huggingface"))
    parser.add_argument("--text-cache", default=str(ROOT / "cache/zero_shot.sqlite"))
    parser.add_argument("--vncorenlp-dir", default=str(ROOT / "cache/vncorenlp"))
    args = parser.parse_args()
    if (
        min(args.batch_size, args.threads) < 1
        or args.max_length < 4
        or (args.limit is not None and args.limit < 1)
    ):
        parser.error("Positive batch-size/threads/limit and max-length >= 4 are required.")
    evaluate(args)


if __name__ == "__main__":
    main()
