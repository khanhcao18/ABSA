"""Check both BERT tokenizers against complete Train/Dev inputs without loading Test or encoders."""

import argparse
from pathlib import Path

from transformers import AutoTokenizer

from training.data import read_split
from transformer_absa.common import MODELS, ROOT, write_json
from transformer_absa.config import (
    DEFAULT_DATA_MANIFEST,
    DEFAULT_DEV,
    DEFAULT_TRAIN,
    SHARED_MODELS,
)
from transformer_absa.data import input_keys, overlap_positions, tokenize, validate_data_manifest
from transformer_absa.preprocessing import TextProcessor


def run(args):
    identity = validate_data_manifest(args.train, args.dev, args.data_manifest)
    frames = {name: read_split(getattr(args, name)) for name in ("train", "dev")}
    result = dict(**identity, models={}, test_loaded=False, encoder_weights_loaded=False)
    for name in args.models:
        spec = MODELS[name]
        print(f"Checking full Train/Dev tokenizer inputs: {name}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(
            spec["identifier"],
            revision=spec["revision"],
            cache_dir=args.hf_cache,
            trust_remote_code=False,
            use_fast=name != "phobert",
            local_files_only=args.offline,
        )
        processor = TextProcessor(spec["preprocessing"], args.text_cache, args.vncorenlp_dir)
        texts = {key: processor.process(list(frame.comment)) for key, frame in frames.items()}
        keys = {
            key: input_keys(tokenize(value, tokenizer, args.max_length))
            for key, value in texts.items()
        }
        overlaps = overlap_positions(texts["train"], texts["dev"], keys["train"], keys["dev"])
        result["models"][name] = dict(
            identifier=spec["identifier"],
            revision=spec["revision"],
            max_length=args.max_length,
            preprocessing_signature=processor.signature,
            train_dev_overlap_positions=overlaps,
        )
        if overlaps:
            result["status"] = "blocked_train_dev_overlap"
            if args.output:
                write_json(args.output, result)
            raise ValueError(
                f"{name}: {len(overlaps)} Dev inputs overlap Train after tokenization; no rows were removed"
            )
    result["status"] = "verified_training_inputs"
    if args.output:
        write_json(args.output, result)
    print(f"Verified {identity['dataset_id']}: {', '.join(args.models)}; Test not loaded.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=SHARED_MODELS, default=list(SHARED_MODELS))
    parser.add_argument("--train", default=DEFAULT_TRAIN)
    parser.add_argument("--dev", default=DEFAULT_DEV)
    parser.add_argument("--data-manifest", default=DEFAULT_DATA_MANIFEST)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--vncorenlp-dir", default=str(ROOT / "cache/vncorenlp"))
    parser.add_argument("--hf-cache", default=str(ROOT / "cache/huggingface"))
    parser.add_argument("--text-cache", default=str(ROOT / "cache/preprocessed.sqlite"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--offline", action="store_true", help="Use cached tokenizer files only")
    args = parser.parse_args()
    if args.max_length < 4:
        parser.error("max-length must be at least 4")
    if args.output and args.output.exists():
        parser.error("Audit output already exists; choose a new file")
    run(args)


if __name__ == "__main__":
    main()
