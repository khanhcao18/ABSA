"""Experiment 1A: frozen common Test, Dev-only thresholds, existing models only."""

import argparse
import csv
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from threadpoolctl import threadpool_limits

from absa.core.evaluation import SENTIMENT_INDEX, targets
from absa.models.svm import ASPECTS
from experiment01.data import freeze_ids, text_overlap, token_keys
from experiment01.metrics import measure, select_threshold
from experiment01.predictors import NeuralPredictor, SVMPredictor
from training.data import ensure_disjoint, read_split, review_key, sha256, transform_for

RUNS = [
    "lstm_raw_seed42",
    "lstm_attention_seed42",
    "joint_share_seed42",
    "joint_without_share_seed42",
    "svm_seed42",
]


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def csv_save(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new/empty output directory; existing experiments are immutable.")
    output.mkdir(parents=True, exist_ok=True)
    for sub in ("predictions", "per_aspect", "confusion", "precision_recall", "latency"):
        (output / sub).mkdir(exist_ok=True)
    protected = {
        str(p): sha256(p)
        for directory in ("experiments/runs", "artifacts")
        for p in Path(directory).rglob("*")
        if p.is_file()
    }
    protected.update(
        {
            str(p): sha256(p)
            for p in [
                *Path(".").glob("*.pth"),
                Path("absa/app/main.py"),
                Path("absa/core/inference.py"),
            ]
        }
    )
    protocol = dict(
        experiment="Experiment 1A",
        created_at=datetime.now(timezone.utc).isoformat(),
        primary_metric="pair_micro_f1",
        device="cpu",
        threads=1,
        batch_size=args.batch_size,
        timing_repeats=args.repeats,
        warmup_reviews=args.batch_size,
        timing_scope="Preprocessing, tokenization/vectorization, forward and canonical score conversion; excludes load, disk, thresholding and metrics. Same CPU, one thread, sequential fixed-size batches. Whole common Test repeated.",
        metric_scale="fractions 0..1",
        sentiment_mapping=SENTIMENT_INDEX,
        absent=-1,
        threshold_protocol="One global threshold per model; Dev score quantiles 0..1 step .01, original default, all/none boundaries. Max Dev Pair Micro F1, tie ACD Micro F1, nearest original threshold, lower threshold.",
        checkpoint_protocol="Reuse best.pt previously selected by Dev per-aspect ACD macro F1; do not reselect using Test or silently substitute primary-metric checkpoints.",
        subset_protocol="Union of Train/Dev text overlaps across all three transforms plus exact truncated input-ID overlaps across all neural models. Retain remaining original Test rows, including within-Test duplicates.",
        cpu=platform.processor(),
        machine=platform.machine(),
        logical_cores=os.cpu_count(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        future_baselines=["PhoBERT", "BamiBERT", "CafeBERT"],
    )
    dump(output / "protocol.json", protocol)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    predictors = [NeuralPredictor(Path("experiments/runs") / name) for name in RUNS[:-1]] + [
        SVMPredictor(Path("experiments/runs") / RUNS[-1])
    ]
    configs = [p.config for p in predictors]
    identities = [c["datasets"] for c in configs]
    for name in ("train", "dev"):
        if len({d[name]["sha256"] for d in identities}) != 1:
            raise ValueError("Models did not use the same splits")
        for identity in identities:
            if sha256(identity[name]["path"]) != identity[name]["sha256"]:
                raise ValueError("Reference hash mismatch")
    train = read_split(identities[0]["train"]["path"])
    dev = read_split(identities[0]["dev"]["path"])
    manifest = json.loads(Path("experiments/splits/derived_seed42/manifest.json").read_text())
    if sha256(manifest["source"]) != manifest["source_sha256"]:
        raise ValueError("Original Train changed")
    original_train = read_split(manifest["source"])
    if set(manifest["source_row_positions"]["train"]) & set(
        manifest["source_row_positions"]["dev"]
    ):
        raise ValueError("Source positions overlap")
    for split, frame in [("train", train), ("dev", dev)]:
        source = original_train.iloc[manifest["source_row_positions"][split]].reset_index(drop=True)
        if not source.equals(frame.reset_index(drop=True)):
            raise ValueError("Derived split does not match source positions")
    for predictor in predictors:
        ensure_disjoint(train, dev, transform_for(predictor.name))
    gc_dev, gs_dev = targets(dev.label)
    # Freeze every threshold before opening Test for evaluation.
    selections = {}
    for predictor in predictors:
        print("DEV threshold selection:", predictor.name, flush=True)
        pred = predictor.predict(list(dev.comment), args.batch_size)
        best, rows = select_threshold(
            gc_dev,
            gs_dev,
            pred["aspect_scores"],
            pred["raw_sentiments"],
            predictor.default_threshold,
        )
        selections[predictor.name] = best
        csv_save(output / "thresholds" / f"{predictor.path.name}.csv", rows)
        dump(output / "model_configs" / f"{predictor.path.name}.json", predictor.metadata)
        print("  selected", best, flush=True)
    dump(
        output / "thresholds.json",
        dict(
            split="dev", dataset_sha256=sha256(identities[0]["dev"]["path"]), selections=selections
        ),
    )
    threshold_digest = sha256(output / "thresholds.json")
    print("All thresholds frozen. Constructing common Test population.", flush=True)
    test_path = Path("datasets/UIT-ViSFD/Test.csv")
    test = read_split(test_path)
    reasons, text_audit = text_overlap(train, dev, test)
    token_audit = {}
    for predictor in predictors[:-1]:
        reference = set(
            token_keys(predictor, list(train.comment) + list(dev.comment), args.batch_size)
        )
        matches = [
            i
            for i, k in enumerate(token_keys(predictor, list(test.comment), args.batch_size))
            if k in reference
        ]
        token_audit[predictor.name] = matches
        for i in matches:
            reasons[i].append("train_or_dev_token_ids:" + predictor.name)
    records = freeze_ids(test, reasons)
    for record in records:
        record["source_index"] = str(test.iloc[record["source_row_position"]].get("index", ""))
    dump(output / "sample_ids.json", records)
    csv_save(
        output / "retained_sample_ids.csv",
        [{k: v for k, v in r.items() if k != "reasons"} for r in records if r["retained"]],
    )
    csv_save(
        output / "excluded_sample_ids.csv",
        [
            dict(**{k: v for k, v in r.items() if k != "reasons"}, reasons=";".join(r["reasons"]))
            for r in records
            if not r["retained"]
        ],
    )
    kept = [r["source_row_position"] for r in records if r["retained"]]
    clean = test.iloc[kept].reset_index(drop=True)
    if clean.empty:
        raise ValueError("No independent Test rows remain")
    clean.to_csv(output / "clean_test.csv", index=False)
    audit = dict(
        source_test=str(test_path),
        source_test_sha256=sha256(test_path),
        source_samples=len(test),
        retained=len(clean),
        excluded=len(reasons),
        text_overlap_positions=text_audit,
        token_overlap_positions=token_audit,
        common_subset_sha256=sha256(output / "clean_test.csv"),
        split_hashes=identities[0],
        official_dev_available=False,
        derived_manifest=manifest,
        original_train_rows=len(original_train),
        train_rows=len(train),
        dev_rows=len(dev),
        within_test_duplicate_rows=len(test) - len({review_key(t) for t in test.comment}),
        within_clean_test_duplicate_rows=len(clean) - len({review_key(t) for t in clean.comment}),
        note="Filtering uses only text/input identity against Train+Dev, never Test outcomes. Labels remain unchanged. No deduplication within official Test.",
        labels="OTHERS ignored as in existing parser; ten categories; absent=-1, Neutral=2.",
    )
    dump(output / "dataset_audit.json", audit)
    gc, gs = targets(clean.label)
    sample_ids = [r["sample_id"] for r in records if r["retained"]]
    results = []
    for predictor in predictors:
        name = predictor.path.name
        print("FINAL Test inference:", predictor.name, "samples", len(clean), flush=True)
        predictor.predict(list(clean.comment.iloc[: args.batch_size]), args.batch_size)
        timings = []
        pred = None
        for repeat in range(args.repeats):
            start = perf_counter()
            current = predictor.predict(list(clean.comment), args.batch_size)
            timings.append(perf_counter() - start)
            if pred is None:
                pred = current
            elif not np.array_equal(
                pred["raw_sentiments"], current["raw_sentiments"]
            ) or not np.allclose(
                pred["aspect_scores"], current["aspect_scores"], atol=1e-7, rtol=1e-6
            ):
                raise ValueError("Repeated CPU inference predictions differ")
            print("  repeat", repeat + 1, "seconds", round(timings[-1], 3), flush=True)
        threshold = selections[predictor.name]["threshold"]
        pc = (pred["aspect_scores"] >= threshold).astype(int)
        ps = pred["raw_sentiments"]
        metrics = measure(gc, gs, pc, ps)
        per_aspect = metrics.pop("per_aspect")
        csv_save(output / "per_aspect" / f"{name}.csv", per_aspect)
        metrics.update(
            model=predictor.name,
            run=name,
            threshold=threshold,
            samples=len(clean),
            latency_mean_seconds=float(np.mean(timings)),
            latency_std_seconds=float(np.std(timings)),
            latency_ms_per_review=float(np.mean(timings) / len(clean) * 1000),
            throughput_reviews_per_second=float(len(clean) / np.mean(timings)),
        )
        results.append(metrics)
        dump(
            output / "latency" / f"{name}.json",
            dict(seconds=timings, protocol=protocol["timing_scope"]),
        )
        with (output / "predictions").joinpath(name + ".jsonl").open("w") as f:
            for i, sample_id in enumerate(sample_ids):

                def labels(c, s):
                    return [
                        dict(
                            aspect=ASPECTS[j],
                            sentiment=(
                                list(SENTIMENT_INDEX)[int(s[j])] if s[j] >= 0 else "UNRESOLVED"
                            ),
                        )
                        for j in range(10)
                        if c[j]
                    ]

                item = dict(
                    sample_id=sample_id,
                    source_row_position=kept[i],
                    comment=str(clean.comment.iloc[i]),
                    gold_labels=labels(gc[i], gs[i]),
                    predicted_labels=labels(pc[i], ps[i]),
                    gold_aspects=gc[i].tolist(),
                    gold_sentiments=gs[i].tolist(),
                    predicted_aspects=pc[i].tolist(),
                    sentiment_head_predictions=ps[i].tolist(),
                    predicted_sentiments=np.where(pc[i], ps[i], -1).tolist(),
                    aspect_scores=pred["aspect_scores"][i].tolist(),
                    aspect_score_kind=predictor.metadata["aspect_score_kind"],
                    sentiment_scores=None
                    if pred["sentiment_scores"] is None
                    else pred["sentiment_scores"][i].tolist(),
                    sentiment_score_kind=predictor.metadata["sentiment_score_kind"],
                )
                f.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
        np.savez_compressed(
            output / "predictions" / f"{name}.npz",
            gold_aspects=gc,
            gold_sentiments=gs,
            predicted_aspects=pc,
            raw_sentiments=ps,
            aspect_scores=pred["aspect_scores"],
            sample_ids=np.asarray(sample_ids),
        )
        precision, recall, thresholds = precision_recall_curve(
            gc.ravel(), pred["aspect_scores"].ravel()
        )
        dump(
            output / "precision_recall" / f"{name}.json",
            dict(
                precision=precision.tolist(),
                recall=recall.tolist(),
                thresholds=thresholds.tolist(),
                average_precision=float(
                    average_precision_score(gc.ravel(), pred["aspect_scores"].ravel())
                ),
                score_kind=predictor.metadata["aspect_score_kind"],
            ),
        )
        # 0/1/2 are polarities, 3 is absent, 4 is detected/unresolved SVM sentiment.
        gold_cm = np.where(gc, gs, 3)
        pred_cm = np.where(pc, np.where(ps < 0, 4, ps), 3)
        end_cm = confusion_matrix(gold_cm.ravel(), pred_cm.ravel(), labels=[0, 1, 2, 3, 4])
        head_cm = confusion_matrix(
            gs[gc.astype(bool)],
            np.where(ps[gc.astype(bool)] < 0, 4, ps[gc.astype(bool)]),
            labels=[0, 1, 2, 3, 4],
        )
        dump(
            output / "confusion" / f"{name}.json",
            dict(
                labels=["Positive", "Negative", "Neutral", "Absent", "Unresolved"],
                end_to_end=end_cm.tolist(),
                gold_aspect_sc=head_cm.tolist(),
            ),
        )
        csv_save(output / "benchmark.csv", results)
        dump(output / "benchmark.json", results)
    if sha256(output / "thresholds.json") != threshold_digest:
        raise ValueError("Thresholds changed during Test evaluation")
    unchanged = all(Path(p).exists() and sha256(p) == digest for p, digest in protected.items())
    if not unchanged:
        raise ValueError("Original run artifact changed")
    dump(
        output / "integrity.json",
        dict(
            all_run_artifacts_unchanged=unchanged,
            thresholds_sha256=threshold_digest,
            protected_artifact_hashes=protected,
            source_code_hashes={
                str(p): sha256(p)
                for p in [
                    Path(__file__),
                    *Path("experiment01").glob("*.py"),
                    Path("absa/core/evaluation.py"),
                    Path("absa/core/preprocessing.py"),
                ]
            },
        ),
    )
    from experiment01.reporting import generate

    generate(output)
    dump(
        output / "status.json",
        dict(status="complete", models=5, samples=len(clean), retrained=False),
    )
    print("Experiment complete:", output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="experiments/exp01_main")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.batch_size < 1 or args.repeats < 2:
        parser.error("Positive batch size and at least two timing repeats required")
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
