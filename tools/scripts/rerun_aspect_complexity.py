"""Recount frozen Test groups from CSV labels and run all seven saved models again."""

import argparse
import gc
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for directory in (ROOT, HERE):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import numpy as np
import torch
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from score_baselines_phobert import check_references, load_predictor, model_slug, predict_batches
from score_bamibert import METRICS, verify_predictions
from absa.core.evaluation import targets
from experiment01.metrics import measure
from training.data import sha256
from transformer_absa.common import fresh_directory, write_csv, write_json
from transformer_absa.data import validate_data_manifest
from transformer_absa.evaluation import frozen_frame, load_protocol, validate_predictor_protocol


def gold_groups(cats, sentiments):
    cats = np.asarray(cats, dtype=bool)
    sentiments = np.asarray(sentiments)
    if cats.shape != sentiments.shape or np.any(cats & ~np.isin(sentiments, [0, 1, 2])):
        raise ValueError("Invalid gold aspect/sentiment labels")
    counts = cats.sum(axis=1)
    distinct = np.asarray([len(set(row[mask].tolist())) for row, mask in zip(sentiments, cats)])
    groups = {"A": counts == 1, "B": (counts > 1) & (distinct == 1), "C": (counts > 1) & (distinct > 1)}
    coverage = sum(mask.astype(int) for mask in groups.values())
    if not np.array_equal(coverage, (counts > 0).astype(int)):
        raise ValueError("Gold groups are not an exclusive, exhaustive partition of labeled reviews")
    return groups, counts == 0


def independent_check(metrics, cats, sentiments, detected, raw):
    mask = cats.astype(bool)
    correct = int((mask & detected & (sentiments == raw) & (raw >= 0)).sum())
    expected = [
        f1_score(cats, detected, average="micro", zero_division=0),
        f1_score(sentiments[mask], raw[mask], labels=[0, 1, 2], average="macro", zero_division=0),
        2 * correct / int(cats.sum() + detected.sum()),
    ]
    for key, value in zip(METRICS, expected):
        if not np.isclose(metrics[key], value, rtol=0, atol=1e-12):
            raise ValueError(f"Independent group metric disagrees: {key}")


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source = args.source.resolve()
    source_protocol = json.loads((source / "protocol.json").read_text())
    source_rows = json.loads((source / "benchmark.json").read_text())
    thresholds = json.loads((source / "thresholds.json").read_text())
    if thresholds["split"] != "dev" or sha256(source / "thresholds.json") != source_protocol["thresholds_sha256"]:
        raise ValueError("Saved Dev thresholds changed")
    protocol_path, protocol = load_protocol()
    if sha256(protocol_path) != source_protocol["test_protocol_sha256"]:
        raise ValueError("Test protocol changed")
    identities = validate_data_manifest(ROOT / "experiments/splits/augmented_v1/train.csv",
        ROOT / "experiments/splits/augmented_v1/dev.csv", ROOT / "experiments/splits/augmented_v1/manifest.json")
    if identities != source_protocol["dataset"]:
        raise ValueError("Training data identity changed")
    # Gold counts come directly from the frozen CSV labels, not from cached predictions.
    frame, ids, positions = frozen_frame(protocol_path, protocol)
    cats, sentiments = targets(frame.label)
    groups, zero = gold_groups(cats, sentiments)
    output = fresh_directory(args.output)
    grouping = dict(source_test_csv=str(protocol_path.parent / "clean_test.csv"),
        source_test_sha256=sha256(protocol_path.parent / "clean_test.csv"),
        count_source="CSV gold labels, independently recounted before new inference",
        total_test_reviews=len(frame), grouped_reviews=int((~zero).sum()), zero_aspect_reviews=int(zero.sum()),
        definitions=dict(A="Exactly one gold aspect", B="At least two gold aspects, all with the same gold sentiment",
                         C="At least two gold aspects, with different gold sentiments"),
        groups={key:dict(samples=int(mask.sum()), sample_ids=np.asarray(ids)[mask].tolist()) for key, mask in groups.items()},
        zero_aspect_sample_ids=np.asarray(ids)[zero].tolist())
    write_json(output / "grouping.json", grouping)
    print("RECOUNT FROM CSV:", {key:int(mask.sum()) for key,mask in groups.items()},
          "zero-aspect:",int(zero.sum()),"total:",len(frame),flush=True)
    write_csv(output / "group_assignments.csv", [dict(sample_id=identifier, source_row_position=position,
        gold_aspects=int(cats[i].sum()), group=next((g for g,m in groups.items() if m[i]), "ZERO_ASPECT"))
        for i,(identifier,position) in enumerate(zip(ids,positions))])
    write_json(output / "thresholds.json", thresholds)
    frozen_hash = sha256(output / "thresholds.json")
    rows, group_rows, verification = [], [], []
    started = datetime.now(timezone.utc).isoformat()
    for old in source_rows:
        name, path = old["model"], Path(old["run"])
        slug = model_slug(name)
        previous_metadata = json.loads((source / "models" / f"{slug}.json").read_text())
        if name == "SVM":
            kind = "svm"
            for artifact, digest in previous_metadata["artifact_hashes"].items():
                if sha256(path / artifact) != digest:
                    raise ValueError("SVM artifact identity changed")
        else:
            kind = "transformer" if name in ("PhoBERT", "BamiBERT") else "neural"
            if sha256(path / "best.pt") != previous_metadata["checkpoint_sha256"]:
                raise ValueError("Model checkpoint identity changed")
        print("LOADING:", name, flush=True)
        predictor = load_predictor(kind, path)
        check_references(predictor.config, identities)
        if kind == "transformer":
            validate_predictor_protocol(predictor, protocol)
        if predictor.metadata.get("epoch") != old["checkpoint_epoch"]:
            raise ValueError("Checkpoint epoch changed")
        threshold = thresholds["selections"][name]["threshold"]
        if threshold != old["threshold"]:
            raise ValueError("Source row differs from its frozen Dev threshold")
        write_json(output / "status.json", dict(status="running", model=name, completed_models=len(rows),
            samples=len(frame), fresh_inference=True))
        clock = perf_counter()
        print("FRESH TEST INFERENCE:", name, flush=True)
        pred = predict_batches(predictor, list(frame.comment), args.batch_size, name)
        detected, raw = pred["aspect_scores"] >= threshold, pred["raw_sentiments"]
        row = measure(cats, sentiments, detected, raw)
        row.pop("per_aspect")
        row.update(model=name, run=str(path), samples=len(frame), threshold=threshold,
                   checkpoint_epoch=predictor.metadata.get("epoch"), seconds=perf_counter()-clock)
        rows.append(row)
        prediction_path = output / f"{slug}.npz"
        np.savez_compressed(prediction_path, sample_ids=np.asarray(ids), gold_aspects=cats,
            gold_sentiments=sentiments, aspect_scores=pred["aspect_scores"],
            predicted_aspects=detected, raw_sentiments=raw)
        verify_predictions(row, prediction_path, ids, cats, sentiments)
        for group, mask in groups.items():
            metric = measure(cats[mask], sentiments[mask], detected[mask], raw[mask])
            metric.pop("per_aspect")
            independent_check(metric, cats[mask], sentiments[mask], detected[mask], raw[mask])
            metric.update(model=name, group=group, samples=int(mask.sum()), threshold=threshold,
                          checkpoint_epoch=predictor.metadata.get("epoch"))
            group_rows.append(metric)
        # Previous predictions are opened only after new inference, solely for a reproducibility comparison.
        with np.load(source / f"{slug}.npz", allow_pickle=False) as prior:
            verification.append(dict(model=name, fresh_inference=True,
                aspect_score_max_absolute_difference=float(np.max(np.abs(pred["aspect_scores"]-prior["aspect_scores"]))),
                aspect_decisions_identical=bool(np.array_equal(detected,prior["predicted_aspects"])),
                sentiment_decisions_identical=bool(np.array_equal(raw,prior["raw_sentiments"])),
                checkpoint_sha256=predictor.metadata.get("checkpoint_sha256"),
                prediction_file_sha256=sha256(prediction_path)))
        write_json(output / "models" / f"{slug}.json", predictor.metadata)
        write_json(output / "benchmark.json", rows)
        write_json(output / "group_metrics.json", group_rows)
        print(name,"Pair F1 A/B/C:", [round(r["pair_micro_f1"]*100,4) for r in group_rows[-3:]],flush=True)
        del predictor, pred
        gc.collect()
    if sha256(output / "thresholds.json") != frozen_hash:
        raise ValueError("Frozen thresholds changed during inference")
    write_csv(output / "scores.csv", [dict(model=r["model"],group=r["group"],samples=r["samples"],
        acd_micro_f1_pct=r["acd_micro_f1"]*100, sc_gold_macro_f1_pct=r["sc_gold_macro_f1"]*100,
        pair_micro_f1_pct=r["pair_micro_f1"]*100) for r in group_rows])
    write_json(output / "validation.json", dict(status="passed", fresh_inference_all_models=True,
        previous_predictions_used_for_figure=False, same_test_ids=True, counts_from_csv=True,
        independent_metric_recomputation=True, thresholds_frozen=True, model_comparisons=verification))
    write_json(output / "protocol.json", dict(source_evaluation=str(source),
        source_benchmark_sha256=sha256(source / "benchmark.json"), thresholds_sha256=frozen_hash,
        test_protocol_sha256=sha256(protocol_path), source_test_sha256=grouping["source_test_sha256"],
        script_sha256=sha256(Path(__file__)), started_utc=started, completed_utc=datetime.now(timezone.utc).isoformat(),
        device="cpu", threads=1, batch_size=args.batch_size,
        inference="Every saved model runs fresh on the full frozen Test, then predictions are scored by gold group",
        groups_counted_from="Frozen Test CSV gold labels", subgroup_threshold_retuning=False))
    write_json(output / "status.json", dict(status="complete", models=len(rows), samples=len(frame),
        fresh_inference=True, group_counts={g:int(m.sum()) for g,m in groups.items()},zero_aspect_reviews=int(zero.sum())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--batch-size",type=int,default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    with threadpool_limits(limits=1):
        run(args)
