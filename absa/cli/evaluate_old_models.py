"""Diagnostic evaluation of preserved serving checkpoints; never trains or tunes."""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from absa.core.evaluation import scores, targets
from absa.core.inference import MAX_TOKENS, MODELS, ROOT, _load_model, get_tokenizer
from absa.paths import CHECKPOINT_DIR, resolve_path
from experiment01.metrics import measure
from experiment01.predictors import NeuralPredictor, SVMPredictor
from training.data import read_split, sha256, transform_for


class OldNeuralPredictor(NeuralPredictor):
    def __init__(self, name):
        self.name = name
        self.model, self.module, _, _ = _load_model(name)
        self.model.cpu().eval()
        self.tokenizer = get_tokenizer()
        self.config = {"max_tokens": MAX_TOKENS}
        self.default_threshold = MODELS[name].threshold


def evaluate(args):
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output must be new/empty; previous results are not overwritten.")
    frame = read_split(args.data)
    source_rows = len(frame)
    if args.limit:
        frame = frame.head(args.limit)
    gold_cats, gold_sents = targets(frame.label)
    output.mkdir(parents=True, exist_ok=True)
    results, provenance = [], []
    for name in args.models:
        print("Evaluating preserved checkpoint:", name, flush=True)
        if name == "SVM":
            predictor = SVMPredictor(args.svm_dir)
            identity = dict(
                model=name,
                directory=str(args.svm_dir),
                artifact_hashes=predictor.metadata["artifact_hashes"],
                origin=predictor.config["origin"],
                probability=predictor.config.get("probability", False),
                threshold="Original SVC.predict, no tuning",
            )
            inputs = [args.svm_dir / "ML_Model", args.svm_dir / "vectorizer_for_ML"]
        else:
            predictor = OldNeuralPredictor(name)
            # Resolve the same optional model-directory override as the serving loader.
            import os

            checkpoint = (
                resolve_path(os.environ.get("ABSA_MODEL_DIR", CHECKPOINT_DIR))
                / MODELS[name].checkpoint
            )
            inputs = [checkpoint]
            identity = dict(
                model=name,
                checkpoint=str(checkpoint),
                checkpoint_sha256=sha256(checkpoint),
                threshold=predictor.default_threshold,
                training_provenance="unverified",
                epoch="Unknown; filename numbers are not verified epoch counters",
            )
        before = {str(p): sha256(p) for p in inputs}
        prediction = predictor.predict(list(frame.comment), args.batch_size)
        if name == "SVM":
            # Preserve the actual fitted SVC decisions, including boundary ties.
            features = predictor.vectorizer.transform(
                [transform_for("SVM")(t) for t in frame.comment]
            )
            detected = predictor.model.predict(features)[:, :10].astype(int)
        else:
            detected = (prediction["aspect_scores"] >= predictor.default_threshold).astype(int)
        raw_sentiments = prediction["raw_sentiments"]
        row = measure(gold_cats, gold_sents, detected, raw_sentiments)
        per_aspect = row.pop("per_aspect")
        masked_sentiments = np.where(detected, raw_sentiments, -1)
        legacy = scores(gold_cats, gold_sents, detected, masked_sentiments)
        row.update(
            model=name,
            samples=len(frame),
            log_style_acd_macro_f1=legacy["acd_per_aspect_positive_macro_f1"] / 100,
            log_style_sc_end_to_end_macro_f1=legacy["sc_end_to_end_three_polarities_macro_f1"]
            / 100,
        )
        slug = name.lower().replace(" + ", "_").replace(" ", "_").replace("/", "_")
        np.savez_compressed(
            output / (slug + "_predictions.npz"),
            gold_aspects=gold_cats,
            gold_sentiments=gold_sents,
            predicted_aspects=detected,
            raw_sentiments=raw_sentiments,
            aspect_scores=prediction["aspect_scores"],
            source_row_positions=np.arange(len(frame)),
        )
        (output / (slug + "_per_aspect.json")).write_text(json.dumps(per_aspect, indent=2) + "\n")
        if not all(sha256(p) == digest for p, digest in before.items()):
            raise RuntimeError("Checkpoint integrity changed")
        results.append(row)
        provenance.append(identity)
        print(
            f"  ACD macro={row['acd_macro_f1'] * 100:.2f}% | SC like training log={row['log_style_sc_end_to_end_macro_f1'] * 100:.2f}% | SC gold={row['sc_gold_macro_f1'] * 100:.2f}% | Pair micro={row['pair_micro_f1'] * 100:.2f}%",
            flush=True,
        )
        payload = dict(
            kind="legacy_checkpoint_diagnostics_not_clean_training_benchmark",
            measured_at=datetime.now(timezone.utc).isoformat(),
            device="cpu",
            threads=1,
            data=str(args.data),
            data_sha256=sha256(args.data),
            source_rows=source_rows,
            evaluated_rows=len(frame),
            subset_limit=args.limit,
            thresholds_tuned=False,
            metric_scale="fractions 0..1; console shows percentages",
            caveat="Original neural training membership is unknown; original-source SVM has known Train/Test contamination. A filtered Test subset cannot establish independence from these old checkpoints. No claims of clean benchmark performance.",
            checkpoint_provenance=provenance,
            models=results,
        )
        (output / "results.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
        with (output / "results.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    print("Saved:", output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--svm-dir", type=Path, default=ROOT / "data/artifacts/svm-probability")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("batch-size and limit must be positive")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        evaluate(args)


if __name__ == "__main__":
    main()
