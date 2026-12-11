"""Measure probabilities on the untouched Test split; never fit on evaluation data."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from absa.cli.train_svm import svm_targets
from absa.core.preprocessing import preprocess_svm
from absa.models.svm import artifact_dir, load_svm


def evaluate(test_path):
    frame = pd.read_csv(test_path, dtype=str, keep_default_na=False)
    model, vectorizer, metadata = load_svm(str(artifact_dir()))
    if not metadata.get("probability"):
        raise ValueError("Bundle SVM này không có xác suất.")
    actual = svm_targets(frame.label)
    features = vectorizer.transform([preprocess_svm(t) for t in frame.comment])
    distributions = model.predict_proba(features)
    log_losses, aspect_briers, sentiment_log_losses = [], [], []
    for i, distribution in enumerate(distributions):
        classes = model.estimators_[i].classes_.tolist()
        log_losses.append(float(log_loss(actual[:, i], distribution, labels=classes)))
        if i < 10:
            aspect_briers.append(
                float(np.mean((distribution[:, classes.index(1)] - actual[:, i]) ** 2))
            )
        else:
            present = actual[:, i - 10] == 1
            idx = [classes.index(int(label)) for label in actual[present, i]]
            selected = distribution[present, :][np.arange(present.sum()), idx]
            sentiment_log_losses.append(float(-np.log(np.maximum(selected, 1e-15)).mean()))
    return dict(
        measured_at=datetime.now(timezone.utc).isoformat(),
        samples=len(frame),
        dataset=str(test_path),
        dataset_sha256=hashlib.sha256(Path(test_path).read_bytes()).hexdigest(),
        artifact_hashes=metadata["hashes"],
        probability_method=metadata["probability_method"],
        acd_mean_binary_brier=float(np.mean(aspect_briers)),
        mean_output_log_loss_including_absence=float(np.mean(log_losses)),
        sc_mean_log_loss_on_gold_present_aspects=float(np.mean(sentiment_log_losses)),
        definitions={
            "acd_mean_binary_brier": "Mean over 10 aspects of mean (P(present)-binary gold)^2; lower is better.",
            "mean_output_log_loss_including_absence": "Unweighted mean log loss of 20 output classifiers; SC includes absence (-1).",
            "sc_mean_log_loss_on_gold_present_aspects": "Mean per-aspect negative log P(gold sentiment), only where the gold aspect is present; probabilities retain the fourth absence class.",
        },
        caveats=[
            "Test is used only for this measurement, not fitting or calibration.",
            "Internal Train-only calibration does not guarantee well-calibrated probabilities on other data.",
            "SVC.predict and predict_proba argmax can differ; UI scores refer to SVC.predict labels.",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=Path("datasets/UIT-ViSFD/Test.csv"))
    parser.add_argument(
        "--output", type=Path, default=Path("evaluations/svm_probability_evaluation.json")
    )
    args = parser.parse_args()
    result = evaluate(args.test)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
