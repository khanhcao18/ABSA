"""Bounded real training smoke: four reduced-width neural runs plus one SVM fit, no Test access."""

import argparse
import json
from pathlib import Path

from absa.cli.train_svm import train
from absa.core.inference import NEURAL_MODELS, get_tokenizer
from training.data import derive_splits, read_split, sha256
from training.engine import train_neural, write_json

SLUGS = {
    "LSTM Raw": "lstm_raw",
    "LSTM + Attention": "lstm_attention",
    "Joint Model Share": "joint_share",
    "Joint Model w/o Share": "joint_without_share",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "auto", "mps", "cuda"], default="cpu")
    parser.add_argument("--allow-nondeterministic", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a new output directory.")
    args.output.mkdir(parents=True, exist_ok=True)
    derive_splits("datasets/UIT-ViSFD/Train.csv", args.output / "data", seed=42, smoke=True)
    frame = read_split(args.output / "data/train.csv")
    frame.head(32).to_csv(args.output / "data/neural_train.csv", index=False)
    tokenizer = get_tokenizer()
    evidence = []
    for key, spec in NEURAL_MODELS.items():
        config = dict(
            model=key,
            train=str(args.output / "data/neural_train.csv"),
            dev=str(args.output / "data/dev.csv"),
            output=str(args.output / SLUGS[key]),
            epochs=2,
            batch_size=8,
            learning_rate=0.003,
            weight_decay=0.01,
            sentiment_weight=1,
            clip_norm=5,
            threshold=spec.threshold,
            selection_metric="acd_per_aspect_positive_macro_f1",
            device=args.device,
            seed=42,
            threads=1,
            embedding_dim=16,
            hidden_dim=8,
            vocab_size=tokenizer.vocab_size if key == "LSTM + Attention" else len(tokenizer),
            max_tokens=128,
            preprocessing=spec.preprocessing,
            freeze_embeddings=False,
            embedding_matrix=None,
            dropout=None,
            deterministic=not args.allow_nondeterministic,
            save_every=0,
            quiet=False,
            smoke=True,
        )
        history = train_neural(config, tokenizer)
        evidence.append(
            dict(
                model=key,
                epochs=len(history),
                train_rows=32,
                dev_rows=16,
                best_checkpoint=str(Path(config["output"]) / "best.pt"),
                history_sha256=sha256(Path(config["output"]) / "history.csv"),
                actual_device=config["actual_device"],
                smoke_only=True,
            )
        )
    meta = train(
        args.output / "data/train.csv", args.output / "svm", dev_path=args.output / "data/dev.csv"
    )
    evidence.append(
        dict(
            model="SVM",
            train_rows=400,
            dev_rows=16,
            probability=False,
            fit_seconds=meta["fit_seconds"],
            smoke_only=True,
        )
    )
    write_json(
        args.output / "smoke_results.json",
        dict(
            test_loaded=False,
            neural_width="embedding=16, attention hidden=8",
            runs=evidence,
            note="Actual fitted models and logs from small real Train-only subsets; these scores are not project performance results.",
        ),
    )
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
