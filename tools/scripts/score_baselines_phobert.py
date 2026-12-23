"""Score current augmented-data baselines and selected PhoBERT on one frozen Test set."""

import argparse
import gc
import json
import re
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from absa.core.evaluation import targets  # noqa: E402
from experiment01.data import token_keys  # noqa: E402
from experiment01.metrics import measure, select_threshold  # noqa: E402
from experiment01.predictors import NeuralPredictor, SVMPredictor  # noqa: E402
from training.data import read_split, review_key, sha256, transform_for  # noqa: E402
from transformer_absa.common import fresh_directory, write_csv, write_json  # noqa: E402
from transformer_absa.data import tokenize, validate_data_manifest  # noqa: E402
from transformer_absa.evaluation import frozen_frame, load_protocol  # noqa: E402
from transformer_absa.predictor import TransformerPredictor  # noqa: E402
from transformer_absa.preprocessing import TextProcessor  # noqa: E402

BASELINES = [
    ("SVM", "svm", "svm_augmented_v1_padding_v2_seed42"),
    ("LSTM Raw", "neural", "lstm_raw_augmented_v1_padding_v2_wd0_lr3e4_es5_seed42"),
    ("LSTM + Attention", "neural", "lstm_attention_augmented_v1_padding_v2_wd0_lr3e4_es5_seed42"),
    ("Joint Share", "neural", "joint_share_augmented_v1_padding_v2_wd0_lr3e4_es5_seed42"),
    (
        "Joint w/o Share",
        "neural",
        "joint_without_share_augmented_v1_padding_v2_wd0_lr3e4_es5_seed42",
    ),
]


def model_slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower().replace("w/o", "without")).strip("_")


def load_predictor(kind, run):
    if kind == "svm":
        return SVMPredictor(run)
    if kind == "neural":
        return NeuralPredictor(run)
    return TransformerPredictor(run, device="cpu", vncorenlp_dir=run / "vncorenlp")


def predict_batches(predictor, texts, batch_size, phase):
    chunks = {}
    for start in range(0, len(texts), batch_size):
        result = predictor.predict(texts[start : start + batch_size], batch_size)
        for key, value in result.items():
            if value is not None:
                chunks.setdefault(key, []).append(value)
        if start == 0 or (start // batch_size + 1) % 20 == 0 or start + batch_size >= len(texts):
            print(f"  {phase}: {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)
    return {key: np.concatenate(values) for key, values in chunks.items()}


def check_references(config, identities):
    for split in ("train", "dev"):
        if config["datasets"][split]["sha256"] != identities["split_hashes"][split]["sha256"]:
            raise ValueError(f"Run uses a different {split} split")


def check_selected_phobert(run, predictor):
    record = json.loads((run / "selection.json").read_text())
    if (
        not record.get("selection_confirmed_by_user")
        or record.get("test_used_for_selection") is not False
        or record["checkpoint_epoch"] != predictor.epoch
        or record["checkpoint_sha256"] != predictor.checkpoint_hash
        or predictor.config["smoke"]
    ):
        raise ValueError("PhoBERT checkpoint is not the user-confirmed, Dev-only selection")
    return record


def input_audit(kind, run, config, reference, test, cache):
    if kind == "transformer":
        processor = TextProcessor(
            config["preprocessing"]["kind"], cache / "preprocessed.sqlite", run / "vncorenlp"
        )
        if processor.signature != config["preprocessing_signature"]:
            raise ValueError("PhoBERT preprocessing signature changed")
        transformed_ref = processor.process(reference)
        transformed_test = processor.process(test)
    else:
        transform = transform_for("SVM" if kind == "svm" else config["model"])
        transformed_ref = [transform(text) for text in reference]
        transformed_test = [transform(text) for text in test]
    ref_text = {review_key(text) for text in transformed_ref}
    text_overlap = [i for i, text in enumerate(transformed_test) if review_key(text) in ref_text]
    token_overlap = []
    if kind != "svm":
        tokenizer = AutoTokenizer.from_pretrained(
            run / "tokenizer", local_files_only=True, trust_remote_code=False, use_fast=False
        )
        length = config["max_length"] if kind == "transformer" else config["max_tokens"]
        tool = SimpleNamespace(inputs=lambda texts: tokenize(texts, tokenizer, length))
        ref_keys = set(token_keys(tool, transformed_ref, 128))
        token_overlap = [
            i for i, key in enumerate(token_keys(tool, transformed_test, 128)) if key in ref_keys
        ]
    return dict(text_overlap_positions=text_overlap, token_overlap_positions=token_overlap)


def run(args):
    if not args.final_test:
        raise ValueError("Explicit --final-test required after checkpoint choices are fixed")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output = fresh_directory(args.output)
    train_path = ROOT / "experiments/splits/augmented_v1/train.csv"
    dev_path = ROOT / "experiments/splits/augmented_v1/dev.csv"
    identities = validate_data_manifest(
        train_path, dev_path, ROOT / "experiments/splits/augmented_v1/manifest.json"
    )
    train, dev = read_split(train_path), read_split(dev_path)
    models = [(name, kind, ROOT / "experiments/runs" / slug) for name, kind, slug in BASELINES]
    models.append(("PhoBERT", "transformer", Path(args.phobert_run).resolve()))
    dev_gold = targets(dev.label)
    selected, configs = {}, {}
    # Freeze every threshold before opening the Test split for scoring.
    for name, kind, path in models:
        print(f"DEV: {name}", flush=True)
        predictor = load_predictor(kind, path)
        check_references(predictor.config, identities)
        if kind == "transformer":
            check_selected_phobert(path, predictor)
        elif kind == "neural":
            status = json.loads((path / "status.json").read_text())
            if status["status"] != "complete":
                raise ValueError(f"Baseline training is incomplete: {name}")
        elif predictor.config.get("origin") != "reconstructed_train_only":
            raise ValueError("Only the uncontaminated Train-only SVM is allowed")
        pred = predict_batches(predictor, list(dev.comment), args.batch_size, "Dev")
        threshold, curve = select_threshold(
            *dev_gold, pred["aspect_scores"], pred["raw_sentiments"], predictor.default_threshold
        )
        selected[name] = threshold
        configs[name] = predictor.config
        write_json(output / "models" / f"{model_slug(name)}.json", predictor.metadata)
        write_csv(output / "thresholds" / f"{model_slug(name)}.csv", curve)
        print("  Frozen threshold:", threshold, flush=True)
        del predictor, pred
        gc.collect()
    write_json(output / "thresholds.json", dict(split="dev", selections=selected))
    threshold_hash = sha256(output / "thresholds.json")
    protocol_path, protocol = load_protocol()
    frame, ids, positions = frozen_frame(protocol_path, protocol)
    reference = list(train.comment) + list(dev.comment)
    audits = {}
    cache = ROOT / "experiments/exp01b_sota/cache"
    cache.mkdir(parents=True, exist_ok=True)
    for name, kind, path in models:
        print(f"INPUT AUDIT: {name}", flush=True)
        audits[name] = input_audit(kind, path, configs[name], reference, list(frame.comment), cache)
        write_json(output / "input_audit.json", audits)
        if any(audits[name].values()):
            raise ValueError(
                f"Additional Train/Dev overlap for {name}; no model-specific filtering is allowed"
            )
    print(f"Common Test verified: {len(frame)} reviews. Starting Test inference.", flush=True)
    gold_cats, gold_sents = targets(frame.label)
    rows = []
    for name, kind, path in models:
        print(f"TEST: {name}", flush=True)
        predictor = load_predictor(kind, path)
        started = perf_counter()
        pred = predict_batches(predictor, list(frame.comment), args.batch_size, "Test")
        threshold = selected[name]["threshold"]
        detected = pred["aspect_scores"] >= threshold
        metrics = measure(gold_cats, gold_sents, detected, pred["raw_sentiments"])
        per_aspect = metrics.pop("per_aspect")
        metrics.update(
            model=name,
            run=str(path),
            samples=len(frame),
            threshold=threshold,
            checkpoint_epoch=predictor.metadata.get("epoch", predictor.config.get("epoch")),
            seconds=perf_counter() - started,
        )
        rows.append(metrics)
        write_json(output / "benchmark.json", rows)
        write_csv(output / "per_aspect" / f"{model_slug(name)}.csv", per_aspect)
        np.savez_compressed(
            output / f"{model_slug(name)}.npz",
            sample_ids=np.asarray(ids),
            gold_aspects=gold_cats,
            gold_sentiments=gold_sents,
            predicted_aspects=detected,
            raw_sentiments=pred["raw_sentiments"],
            aspect_scores=pred["aspect_scores"],
        )
        print(
            "  ACD / SC gold / Pair:",
            *[
                round(metrics[k] * 100, 4)
                for k in ("acd_micro_f1", "sc_gold_macro_f1", "pair_micro_f1")
            ],
            flush=True,
        )
        del predictor, pred
        gc.collect()
    if sha256(output / "thresholds.json") != threshold_hash:
        raise ValueError("Frozen Dev thresholds changed during Test evaluation")
    compact = [
        dict(
            model=r["model"],
            epoch=r["checkpoint_epoch"],
            samples=r["samples"],
            acd_micro_f1_pct=r["acd_micro_f1"] * 100,
            sc_gold_macro_f1_pct=r["sc_gold_macro_f1"] * 100,
            pair_micro_f1_pct=r["pair_micro_f1"] * 100,
            threshold=r["threshold"],
        )
        for r in rows
    ]
    write_csv(output / "scores.csv", compact)
    write_json(
        output / "protocol.json",
        dict(
            dataset=identities,
            test_protocol=str(protocol_path),
            test_protocol_sha256=sha256(protocol_path),
            test_data_sha256=sha256(protocol_path.parent / "clean_test.csv"),
            samples=len(frame),
            source_row_positions=positions,
            threshold_protocol="Dev-only global pair F1 optimization using existing fixed quantile recipe",
            checkpoint_protocol="Saved best baseline checkpoints; user-confirmed PhoBERT epoch 7; no Test reselection",
            thresholds_sha256=threshold_hash,
            device="cpu",
            threads=1,
            latency_benchmark=False,
            figures_generated=False,
        ),
    )
    write_json(
        output / "status.json",
        dict(status="complete", models=6, samples=len(frame), test_evaluated=True),
    )
    return compact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--phobert-run",
        type=Path,
        default=ROOT / "experiments/exp01b_sota/runs/phobert_colab_lr2e5_epoch7_imported",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--final-test", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
