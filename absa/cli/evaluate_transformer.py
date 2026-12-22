"""Final Test evaluation of a FULL Transformer run on certified common frozen IDs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from absa.core.evaluation import targets
from experiment01.metrics import measure
from training.data import sha256
from transformer_absa.common import fresh_directory, write_csv, write_json
from transformer_absa.evaluation import (
    audit_training_test_overlap,
    benchmark,
    frozen_frame,
    load_protocol,
    save_confusions,
    validate_predictor_protocol,
    write_predictions,
)
from transformer_absa.predictor import TransformerPredictor
from transformer_absa.runtime import hardware, memory


def run(args):
    if not args.final_test:
        raise ValueError("Use --final-test only after Dev choices are frozen")
    checkpoint = torch.load(Path(args.run) / "best.pt", weights_only=True, map_location="cpu")
    if checkpoint["config"]["smoke"]:
        raise ValueError("Smoke checkpoints cannot enter the final Test benchmark")
    status = json.loads((Path(args.run) / "status.json").read_text())
    if status["status"] != "complete":
        raise ValueError("Full run is incomplete; recover training first")
    del checkpoint
    path, protocol = load_protocol(args.protocol)
    output = fresh_directory(args.output)
    predictor = TransformerPredictor(args.run, args.device, vncorenlp_dir=args.vncorenlp_dir)
    validate_predictor_protocol(predictor, protocol)
    reference_paths = {}
    for split in ("train", "dev"):
        identity = predictor.config["datasets"][split]
        reference_path = getattr(args, split + "_reference", None) or identity["path"]
        reference_paths[split] = reference_path
        if sha256(reference_path) != identity["sha256"]:
            raise ValueError(
                "Training/reference split hash changed; relocate identical files with recorded paths or evaluate on the training machine"
            )
    data_path = path.parent / "clean_test.csv"
    frame, ids, positions = frozen_frame(path, protocol)
    if predictor.config.get("data_manifest_sha256"):
        audit = audit_training_test_overlap(predictor, reference_paths, frame)
        write_json(output / "training_reference_audit.json", audit)
        if audit["test_overlap_positions"]:
            raise ValueError(
                "New Train/Dev inputs overlap frozen Test. Prepare a new common evaluation "
                "protocol before scoring; no rows were removed."
            )
    texts = list(frame.comment)

    def prepare(values):
        return {
            k: v.to(predictor.device)
            for k, v in predictor.inputs(values).items()
            if k in ("input_ids", "attention_mask")
        }

    def forward(encoded):
        return predictor.model(encoded["input_ids"], encoded["attention_mask"])

    prediction, timing = benchmark(
        predictor,
        texts,
        args.batch_size,
        args.repeats,
        predictor.device,
        prepare,
        forward,
        transformer=True,
    )
    gc, gs = targets(frame.label)
    detected = (prediction["aspect_scores"] >= predictor.threshold).astype(int)
    metrics = measure(gc, gs, detected, prediction["raw_sentiments"])
    per_aspect = metrics.pop("per_aspect")
    present = gc.astype(bool)
    metrics.update(
        model=predictor.name,
        run=str(args.run),
        samples=len(frame),
        evaluation_version=protocol["version"],
        sc_gold_accuracy=float((gs[present] == prediction["raw_sentiments"][present]).mean()),
        threshold=predictor.threshold,
        checkpoint_epoch=predictor.epoch,
        checkpoint_sha256=predictor.checkpoint_hash,
        total_parameters=predictor.config["total_parameters"],
        trainable_parameters=predictor.config["trainable_parameters"],
        checkpoint_size_bytes=(Path(args.run) / "best.pt").stat().st_size,
        training_seconds=status["training_seconds"],
        hardware=hardware(predictor.device),
        batch_size=args.batch_size,
        repeats=args.repeats,
        precision="float32",
        resources=memory(predictor.device),
        latency_end_to_end=timing["end_to_end"],
        latency_model_forward=timing["encoded_model_forward"],
        protocol_sha256=sha256(path),
        data_sha256=sha256(data_path),
        training_dataset_id=predictor.config.get("dataset_id", "experiment1a-derived"),
        training_data_manifest_sha256=predictor.config.get("data_manifest_sha256"),
        training_split_hashes={
            split: predictor.config["datasets"][split]["sha256"] for split in ("train", "dev")
        },
    )
    write_json(output / "metrics.json", metrics)
    write_csv(output / "per_aspect.csv", per_aspect)
    write_json(output / "latency.json", timing)
    write_predictions(
        output / "predictions.jsonl", frame, ids, positions, gc, gs, detected, prediction
    )
    np.savez_compressed(
        output / "predictions.npz",
        gold_aspects=gc,
        gold_sentiments=gs,
        predicted_aspects=detected,
        raw_sentiments=prediction["raw_sentiments"],
        aspect_scores=prediction["aspect_scores"],
        sample_ids=np.asarray(ids),
        **{
            key: prediction[key]
            for key in ("aspect_logits", "sentiment_logits", "sentiment_scores")
            if prediction.get(key) is not None
        },
    )
    save_confusions(output / "confusion.json", gc, gs, detected, prediction["raw_sentiments"])
    write_json(
        output / "status.json",
        dict(status="complete", smoke=False, samples=len(frame), test_evaluated=True),
    )
    print(json.dumps(metrics, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--protocol", type=Path)
    p.add_argument("--final-test", action="store_true")
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--vncorenlp-dir")
    p.add_argument("--train-reference", type=Path)
    p.add_argument("--dev-reference", type=Path)
    args = p.parse_args()
    if args.batch_size < 1 or args.repeats < 2:
        p.error("Positive batch size and at least two repetitions required")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
