"""Evaluate a newly trained run; accessing a Test split requires an explicit final-test flag."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from absa.core.evaluation import SENTIMENT_INDEX, scores, targets
from absa.models.svm import SENTIMENTS, load_svm
from training.data import encode_frame, read_split, review_key, sha256, transform_for
from training.engine import run_pass, write_json
from training.models import choose_device, make_model


def checked_frame(frame, references, key, exclude_overlap=False):
    transform = transform_for(key)
    raw_keys = set()
    transformed_keys = set()
    for reference in references:
        raw_keys.update(review_key(t) for t in reference.comment)
        transformed_keys.update(review_key(transform(t)) for t in reference.comment)
    positions = [
        i
        for i, text in enumerate(frame.comment)
        if review_key(text) in raw_keys or review_key(transform(text)) in transformed_keys
    ]
    if positions and not exclude_overlap:
        raise ValueError(
            f"Data leakage: {len(positions)} evaluation rows overlap training/development. "
            "Use --exclude-overlap only if you intend a separately labelled filtered evaluation subset."
        )
    kept = frame.drop(frame.index[positions]).copy()
    if kept.empty:
        raise ValueError("No independent evaluation reviews remain.")
    return kept, positions


def reference_frame(path, recorded):
    if sha256(path) != recorded["sha256"]:
        raise ValueError(
            "Reference split hash differs from the run's recorded training/development data."
        )
    return read_split(path)


def evaluate(args):
    if args.split == "test" and not args.final_test:
        raise ValueError(
            "Test is reserved for final evaluation. Pass --final-test only after all Dev choices are frozen."
        )
    output = Path(args.output)
    if output.exists():
        raise ValueError(
            "Evaluation output already exists; choose a new path to preserve previous evidence."
        )
    frame = read_split(args.data)
    original_samples = len(frame)
    if args.run:
        checkpoint = torch.load(
            Path(args.run) / args.checkpoint, map_location="cpu", weights_only=True
        )
        config = checkpoint["config"].copy()
        key = config["model"]
        train_path = args.train_reference or config["datasets"]["train"]["path"]
        references = [reference_frame(train_path, config["datasets"]["train"])]
        if args.split == "test":
            dev_path = args.dev_reference or config["datasets"]["dev"]["path"]
            references.append(reference_frame(dev_path, config["datasets"]["dev"]))
        frame, excluded = checked_frame(frame, references, key, args.exclude_overlap)
        model, module = make_model(config)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        for name, digest in config.get("tokenizer_hashes", {}).items():
            if sha256(Path(args.run) / "tokenizer" / name) != digest:
                raise ValueError("Saved tokenizer no longer matches the training run.")
        tokenizer = AutoTokenizer.from_pretrained(
            Path(args.run) / "tokenizer",
            use_fast=False,
            local_files_only=True,
            trust_remote_code=False,
        )
        dataset = encode_frame(frame, module, tokenizer, key, config["max_tokens"])
        device = choose_device(args.device)
        torch.set_num_threads(args.threads)
        model.to(device)
        config["quiet"] = args.quiet
        result = run_pass(
            model,
            module,
            key,
            DataLoader(dataset, batch_size=args.batch_size),
            device,
            config,
            epoch=checkpoint["epoch"],
        )
        result.update(
            model=key,
            checkpoint=str(Path(args.run) / args.checkpoint),
            checkpoint_sha256=sha256(Path(args.run) / args.checkpoint),
            epoch=checkpoint["epoch"],
            initialization=config["initialization"],
            device=str(device),
            selection_metric=checkpoint["selection_metric"],
        )
    else:
        model, vectorizer, metadata = load_svm(str(Path(args.svm_dir).resolve()))
        if args.split == "test" and metadata["origin"] == "original_project_artifacts":
            raise ValueError(
                "Original SVM has known Train/Test contamination; use evaluate.py for explicitly labelled diagnostics."
            )
        train_path = args.train_reference or metadata["datasets"]["train"]["path"]
        references = [reference_frame(train_path, metadata["datasets"]["train"])]
        if args.split == "test" and metadata["datasets"].get("dev"):
            dev_path = args.dev_reference or metadata["datasets"]["dev"]["path"]
            references.append(reference_frame(dev_path, metadata["datasets"]["dev"]))
        frame, excluded = checked_frame(frame, references, "SVM", args.exclude_overlap)
        started = perf_counter()
        raw = model.predict(vectorizer.transform([transform_for("SVM")(t) for t in frame.comment]))
        cats = raw[:, :10].astype(int)
        sents = np.full(cats.shape, -1)
        for code, label in SENTIMENTS.items():
            sents[(raw[:, 10:] == code) & (cats == 1)] = SENTIMENT_INDEX[label]
        result = dict(
            model="SVM",
            **scores(*targets(frame.label), cats, sents),
            seconds=perf_counter() - started,
            artifact_hashes=metadata["hashes"],
            probability_method=metadata.get("probability_method"),
            device="cpu",
        )
    result.update(
        split=args.split,
        samples=len(frame),
        data=str(Path(args.data).resolve()),
        data_sha256=sha256(args.data),
        final_test=bool(args.final_test),
        source_samples=original_samples,
        excluded_source_row_positions=excluded,
        evaluation_kind="filtered_overlap_free_subset" if excluded else "full_disjoint_split",
        metric_definitions="See evaluation.py; SC with absence, SC on gold aspects and three-polarity end-to-end scores are distinct.",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path)
    source.add_argument("--svm-dir", type=Path)
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument(
        "--exclude-overlap",
        action="store_true",
        help="Explicitly evaluate a filtered copy and report excluded source row positions; originals remain unchanged",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--train-reference", type=Path, help="Original run's Train CSV if the run has moved"
    )
    parser.add_argument("--dev-reference", type=Path)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        parser.error("threads and batch-size must be positive")
    print(json.dumps(evaluate(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
