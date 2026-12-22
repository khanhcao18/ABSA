"""Full pretrained-encoder fine-tuning; use --smoke for bounded real Train/Dev tests."""

import argparse
from pathlib import Path

from transformer_absa.common import MODELS, ROOT
from transformer_absa.engine import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", choices=list(MODELS), required=True)
    parser.add_argument("--pretrained-model")
    parser.add_argument("--revision")
    parser.add_argument("--train", default="experiments/splits/derived_seed42/train.csv")
    parser.add_argument("--dev", default="experiments/splits/derived_seed42/dev.csv")
    parser.add_argument("--experiment-a", default="experiments/exp01_main")
    parser.add_argument(
        "--data-manifest",
        help="Explicit versioned Train/Dev manifest; otherwise enforce historical Experiment 1A splits",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--sentiment-loss-weight", type=float, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--clip-norm", type=float, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    parser.add_argument("--dynamic-padding", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=2, help="0 disables early stopping")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument(
        "--preserve-resume-pair",
        action="store_true",
        help="Keep previous best until last.pt commits; useful on persistent Drive storage",
    )
    parser.add_argument("--strict-determinism", action="store_true")
    parser.add_argument("--allow-large-model", action="store_true")
    parser.add_argument(
        "--resume",
        type=Path,
        help="last.pt from an interrupted run; requires NEW output and identical schedule",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--train-limit", type=int, default=16)
    parser.add_argument("--dev-limit", type=int, default=8)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--vncorenlp-dir", default=str(ROOT / "cache/vncorenlp"))
    parser.add_argument("--text-cache", default=str(ROOT / "cache/preprocessed.sqlite"))
    parser.add_argument("--hf-cache", default=str(ROOT / "cache/huggingface"))
    args = parser.parse_args()
    config = vars(args)
    spec = MODELS[args.model_name]
    if args.pretrained_model and args.pretrained_model != spec["identifier"] and not args.revision:
        parser.error(
            "A custom pretrained checkpoint requires an explicit immutable --revision and the selected preprocessing policy must be verified."
        )
    config["pretrained_model"] = args.pretrained_model or spec["identifier"]
    config["revision"] = args.revision or spec["revision"]
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.gradient_accumulation_steps < 1
        or args.max_length < 4
        or args.threads < 1
        or args.patience < 0
        or args.num_workers < 0
    ):
        parser.error("Invalid positive training dimensions or patience")
    if (
        args.learning_rate <= 0
        or args.clip_norm <= 0
        or args.sentiment_loss_weight < 0
        or args.weight_decay < 0
        or not 0 <= args.warmup_ratio < 1
        or not 0 <= args.dropout < 1
    ):
        parser.error("Invalid optimizer/loss/dropout settings")
    if args.smoke and (
        args.epochs > 2 or not 1 <= args.train_limit <= 64 or not 1 <= args.dev_limit <= 32
    ):
        parser.error("Smoke must be at most 2 epochs, 64 Train and 32 Dev examples")
    config["resume"] = str(args.resume) if args.resume else None
    train(config)


if __name__ == "__main__":
    main()
