"""Verify Experiment 1A from actual artifacts, not directory existence."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from absa.core.evaluation import targets
from experiment01.metrics import measure
from training.data import read_split, sha256
from transformer_absa.common import write_json


def audit_experiment_a(root="experiments/exp01_main"):
    root = Path(root)
    checks = {}
    status = json.loads((root / "status.json").read_text())
    checks["evaluation_complete"] = status.get("status") == "complete" and status.get("models") == 5
    protocol = json.loads((root / "protocol.json").read_text())
    checks["primary_metric"] = protocol["primary_metric"] == "pair_micro_f1"
    metadata = json.loads((root / "dataset_audit.json").read_text())
    checks["clean_test_hash"] = sha256(root / "clean_test.csv") == metadata["common_subset_sha256"]
    records = json.loads((root / "sample_ids.json").read_text())
    ids = [r["sample_id"] for r in records if r["retained"]]
    frame = read_split(root / "clean_test.csv")
    checks["unique_frozen_ids"] = len(ids) == len(set(ids)) == len(frame) == metadata["retained"]
    checks["source_test_hash"] = sha256(metadata["source_test"]) == metadata["source_test_sha256"]
    original = read_split(metadata["source_test"])
    positions = [r["source_row_position"] for r in records if r["retained"]]
    checks["clean_rows_and_labels_match_source"] = (
        original.iloc[positions].reset_index(drop=True).equals(frame.reset_index(drop=True))
    )
    gold = targets(frame.label)
    model_results = []
    rows = json.loads((root / "benchmark.json").read_text())
    for row in rows:
        run = Path("experiments/runs") / row["run"]
        data = np.load(root / "predictions" / f"{row['run']}.npz")
        valid = (
            data["sample_ids"].tolist() == ids
            and np.array_equal(data["gold_aspects"], gold[0])
            and np.array_equal(data["gold_sentiments"], gold[1])
        )
        calculated = measure(
            data["gold_aspects"],
            data["gold_sentiments"],
            data["predicted_aspects"],
            data["raw_sentiments"],
        )
        valid = valid and all(
            np.isclose(v, calculated[k], rtol=0, atol=1e-12)
            for k, v in row.items()
            if k in calculated and k != "per_aspect"
        )
        if row["model"] == "SVM":
            from absa.models.svm import load_svm

            fitted, _, meta = load_svm(str(run.resolve()))
            log = json.loads((run / "fit_log.json").read_text())
            complete = len(fitted.estimators_) == 20 and [r["stage"] for r in log] == ["fit", "dev"]
            completion = dict(
                completed=complete,
                estimators=len(fitted.estimators_),
                fit_seconds=meta["fit_seconds"],
            )
            datasets = meta["datasets"]
        else:
            state = json.loads((run / "status.json").read_text())
            history = list(csv.DictReader((run / "history.csv").open()))
            checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
            config = json.loads((run / "config.json").read_text())
            best = json.loads((run / "best.json").read_text())
            last = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
            expected_steps = 20 * (
                (config["train_samples"] + config["batch_size"] - 1) // config["batch_size"]
            )
            optimizer_steps = {
                int(v["step"]) for v in last["optimizer_state_dict"]["state"].values()
            }
            complete = (
                state["status"] == "complete"
                and config["epochs"] == 20
                and not config.get("smoke")
                and [int(r["epoch"]) for r in history] == list(range(1, 21))
                and last["epoch"] == 20
                and optimizer_steps == {expected_steps}
            )
            best_row = max(history, key=lambda r: float(r["selection_value"]))
            complete = complete and best["epoch"] == checkpoint["epoch"] == int(best_row["epoch"])
            complete = complete and checkpoint["config"] == config
            complete = complete and all(
                sha256(run / "tokenizer" / n) == h for n, h in config["tokenizer_hashes"].items()
            )
            completion = dict(
                completed=complete,
                epochs=len(history),
                best_epoch=checkpoint["epoch"],
                optimizer_steps=list(optimizer_steps),
                checkpoint_sha256=sha256(run / "best.pt"),
            )
            datasets = config["datasets"]
            del last, checkpoint
        complete = complete and all(sha256(d["path"]) == d["sha256"] for d in datasets.values())
        completion["completed"] = complete
        checks[row["run"]] = bool(valid and complete)
        model_results.append(
            dict(
                model=row["model"],
                run=row["run"],
                evaluation_valid=bool(valid),
                training=completion,
            )
        )
    checks["five_results"] = len(rows) == 5
    if (root / "artifact_manifest.json").exists():
        artifacts = json.loads((root / "artifact_manifest.json").read_text())
        checks["artifact_manifest"] = all(
            (root / name).is_file() and sha256(root / name) == digest
            for name, digest in artifacts.items()
        )
    report = dict(
        valid=all(checks.values()),
        checks=checks,
        models=model_results,
        primary_metric=protocol["primary_metric"],
        threshold_protocol=protocol["threshold_protocol"],
        frozen_samples=len(ids),
        train_dev=metadata["split_hashes"],
        unresolved=[
            "Frozen 1A protocol uses derived Dev 6813/973; recovered official Dev is reference-only",
            "Original FastText assets missing: neural random-embedding baselines",
            "Old checkpoints selected using Dev ACD macro F1, not pair micro F1",
            "Shared/nonshared dropout differs",
            "Single-seed estimates; Test has now been inspected in Experiment 1A",
        ],
    )
    return report


if __name__ == "__main__":
    report = audit_experiment_a()
    write_json("experiments/exp01b_sota/experiment1a_audit.json", report)
    print(json.dumps(report, indent=2))
    if not report["valid"]:
        raise SystemExit(1)
