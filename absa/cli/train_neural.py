"""Train one ABSA neural model from fresh weights, with development-only selection."""

import argparse
import math
from pathlib import Path

from absa.core.inference import NEURAL_MODELS, get_tokenizer
from absa.models.padding import MASKED_PADDING
from training.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_PATIENCE,
    DEFAULT_WEIGHT_DECAY,
    training_profile,
)
from training.engine import METRICS, train_neural


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=list(NEURAL_MODELS))
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=DEFAULT_WEIGHT_DECAY,
        help="Adam L2 penalty; default 0 avoids collapsing randomly initialized embeddings",
    )
    parser.add_argument("--sentiment-weight", type=float, default=1)
    parser.add_argument("--clip-norm", type=float, default=5)
    parser.add_argument("--threshold", type=float)
    parser.add_argument(
        "--selection-metric", choices=METRICS, default="acd_per_aspect_positive_macro_f1"
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=DEFAULT_PATIENCE,
        help="Stop after N consecutive epochs without a better Dev selection metric; 0 disables",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--embedding-dim", type=int)
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=128,
        help="Attention LSTM hidden size; other models use embedding_dim/2 per direction",
    )
    init = parser.add_mutually_exclusive_group(required=True)
    init.add_argument(
        "--random-embeddings",
        action="store_true",
        help="Explicit random-embedding baseline, not FastText reproduction",
    )
    init.add_argument(
        "--embedding-matrix", type=Path, help="Numpy matrix aligned to the pinned BKAI token IDs"
    )
    parser.add_argument("--freeze-embeddings", action="store_true")
    parser.add_argument(
        "--dropout",
        type=float,
        help="Override existing Dropout modules (use equal rates for a controlled sharing ablation)",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="Optional epoch snapshots; default keeps best and last only",
    )
    parser.add_argument("--allow-nondeterministic", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Label and bound this run to <=400 Train / 64 Dev reviews and <=3 epochs",
    )
    args = parser.parse_args()
    if args.patience < 0:
        parser.error("Patience must be nonnegative; 0 disables early stopping.")
    if min(args.epochs, args.batch_size, args.threads, args.hidden_dim) < 1 or args.save_every < 0:
        parser.error("Epochs, batch size, threads and hidden dimension must be positive.")
    if not all(math.isfinite(v) and v > 0 for v in (args.learning_rate, args.clip_norm)):
        parser.error("Learning rate and clipping norm must be finite and positive.")
    if not all(math.isfinite(v) and v >= 0 for v in (args.weight_decay, args.sentiment_weight)):
        parser.error("Weight decay and sentiment loss weight must be finite and nonnegative.")
    if args.dropout is not None and not 0 <= args.dropout < 1:
        parser.error("Dropout must be in [0,1).")
    threshold = NEURAL_MODELS[args.model].threshold if args.threshold is None else args.threshold
    if not 0.05 <= threshold <= 0.95:
        parser.error("Threshold must be in [0.05,0.95]. Choose it using Dev only.")
    tokenizer = get_tokenizer()
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(
        threshold=threshold,
        deterministic=not args.allow_nondeterministic,
        embedding_dim=args.embedding_dim
        if args.embedding_dim is not None
        else (300 if args.model == "LSTM + Attention" else 150),
        vocab_size=tokenizer.vocab_size if args.model == "LSTM + Attention" else len(tokenizer),
        max_tokens=128,
        padding_semantics=MASKED_PADDING,
        pad_token_id=tokenizer.pad_token_id,
        preprocessing=NEURAL_MODELS[args.model].preprocessing,
        training_profile=training_profile(args.weight_decay),
    )
    train_neural(config, tokenizer)


if __name__ == "__main__":
    main()
