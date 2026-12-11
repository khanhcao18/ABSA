"""Reload a bounded Train/Dev smoke checkpoint, validate real predictions; never open Test."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from absa.core.evaluation import targets
from experiment01.metrics import measure
from training.data import read_split
from transformer_absa.common import write_json
from transformer_absa.evaluation import write_predictions
from transformer_absa.predictor import TransformerPredictor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(1)
    predictor = TransformerPredictor(args.run, args.device)
    if not predictor.config["smoke"]:
        raise ValueError("This verifier is for bounded smoke runs")
    frame = read_split(predictor.config["dev"]).head(predictor.config["actual_dev_samples"])
    prediction = predictor.predict(list(frame.comment), predictor.config["batch_size"])
    gc, gs = targets(frame.label)
    metrics = measure(
        gc, gs, prediction["aspect_scores"] >= predictor.threshold, prediction["raw_sentiments"]
    )
    metrics.pop("per_aspect")
    verification = json.loads((args.run / "training_verification.json").read_text())
    assert verification["nonzero_encoder_gradients"] and verification["encoder_optimizer_updated"]
    assert prediction["aspect_scores"].shape == (len(frame), 10)
    assert prediction["sentiment_scores"].shape == (len(frame), 10, 3)
    assert (
        np.isfinite(prediction["aspect_scores"]).all()
        and np.isfinite(prediction["sentiment_scores"]).all()
    )
    checkpoint = torch.load(args.run / "best.pt", map_location="cpu", weights_only=True)
    match = all(
        np.isclose(v, metrics[k], atol=1e-8)
        for k, v in checkpoint["dev_metrics"].items()
        if k in metrics
    )
    result = dict(
        status="passed",
        smoke=True,
        not_benchmark=True,
        test_evaluated=False,
        reload_device=args.device,
        samples=len(frame),
        shape_and_finiteness_verified=True,
        checkpoint_reloaded=True,
        same_backend_dev_metrics_match=bool(match),
        dev_metrics=metrics,
        training_verification=verification,
    )
    if args.device == predictor.config["actual_device"] and not match:
        raise ValueError("Same-device checkpoint metrics do not replay")
    prediction_path = args.run / ("predictions_dev_" + args.device + ".jsonl")
    if not prediction_path.exists():
        write_predictions(
            prediction_path,
            frame,
            [f"UIT-ViSFD:DerivedDev:{i:06d}" for i in range(len(frame))],
            list(range(len(frame))),
            gc,
            gs,
            (prediction["aspect_scores"] >= predictor.threshold).astype(int),
            prediction,
        )
    result["actual_dev_prediction_file"] = str(prediction_path)
    write_json(args.run / ("reload_" + args.device + ".json"), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
