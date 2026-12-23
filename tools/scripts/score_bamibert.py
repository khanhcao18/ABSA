"""Score a completed BamiBERT run and extend a verified six-model Test table."""

import argparse
import json
import shutil
import sys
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

from score_baselines_phobert import check_references, model_slug, predict_batches
from absa.core.evaluation import targets
from experiment01.data import token_keys
from experiment01.metrics import measure, select_threshold
from training.data import read_split, review_key, sha256
from transformer_absa.common import fresh_directory, write_csv, write_json
from transformer_absa.data import validate_data_manifest
from transformer_absa.evaluation import frozen_frame, load_protocol, validate_predictor_protocol
from transformer_absa.predictor import TransformerPredictor

METRICS = ("acd_micro_f1", "sc_gold_macro_f1", "pair_micro_f1")
EXPECTED_MODELS = ["SVM", "LSTM Raw", "LSTM + Attention", "Joint Share", "Joint w/o Share", "PhoBERT"]


def verify_selection(run, predictor):
    status = json.loads((run / "status.json").read_text())
    best = json.loads((run / "best.json").read_text())
    history = json.loads((run / "history.json").read_text())
    selected = max(history, key=lambda r: r["val_pair_micro_f1"])
    if (
        status.get("status") != "complete"
        or status.get("smoke") is not False
        or predictor.config.get("smoke") is not False
        or predictor.name != "bamibert"
        or predictor.config.get("selection_metric") != "Dev threshold-optimized pair_micro_f1"
        or status["completed_epochs"] != len(history)
        or not (predictor.epoch == best["epoch"] == status["best_epoch"] == selected["epoch"])
        or not np.isclose(best["threshold"], predictor.threshold, atol=1e-12, rtol=0)
        or not np.isclose(best["dev_pair_micro_f1"], selected["val_pair_micro_f1"], atol=1e-12, rtol=0)
    ):
        raise ValueError("BamiBERT checkpoint does not match the completed Dev-only best selection")
    if json.loads((run / "config.json").read_text()) != predictor.config:
        raise ValueError("Checkpoint config differs from downloaded config")
    return dict(training_status=status, best=best, checkpoint_sha256=predictor.checkpoint_hash)


def verify_predictions(row, prediction_path, ids, gold_cats, gold_sents):
    """Independently check reused/new scores against the exact frozen population."""
    with np.load(prediction_path, allow_pickle=False) as p:
        for key, expected in (
            ("sample_ids", np.asarray(ids)),
            ("gold_aspects", gold_cats),
            ("gold_sentiments", gold_sents),
        ):
            if not np.array_equal(p[key], expected):
                raise ValueError(f"Different frozen Test {key}: {row['model']}")
        scores, detected, raw = p["aspect_scores"], p["predicted_aspects"], p["raw_sentiments"]
        if not np.isfinite(scores).all() or not np.array_equal(detected, scores >= row["threshold"]):
            raise ValueError("Saved predictions disagree with the frozen threshold")
        mask = gold_cats.astype(bool)
        correct = int((mask & detected & (gold_sents == raw) & (raw >= 0)).sum())
        independent = dict(
            acd_micro_f1=f1_score(gold_cats, detected, average="micro", zero_division=0),
            sc_gold_macro_f1=f1_score(gold_sents[mask], raw[mask], labels=[0, 1, 2], average="macro", zero_division=0),
            pair_micro_f1=2 * correct / (gold_cats.sum() + detected.sum()),
        )
        for metric, actual in independent.items():
            if not np.isclose(row[metric], actual, atol=1e-12, rtol=0):
                raise ValueError(f"Saved metric mismatch: {row['model']} {metric}")


def run(args):
    if not args.final_test:
        raise ValueError("Explicit --final-test required after checkpoint selection")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source, model_run = args.base_evaluation.resolve(), args.run.resolve()
    identities = validate_data_manifest(
        ROOT / "experiments/splits/augmented_v1/train.csv",
        ROOT / "experiments/splits/augmented_v1/dev.csv",
        ROOT / "experiments/splits/augmented_v1/manifest.json",
    )
    old_protocol = json.loads((source / "protocol.json").read_text())
    old_status = json.loads((source / "status.json").read_text())
    old_thresholds = json.loads((source / "thresholds.json").read_text())
    old_rows = json.loads((source / "benchmark.json").read_text())
    protocol_path, protocol = load_protocol()
    if (
        old_status.get("status") != "complete"
        or [r["model"] for r in old_rows] != EXPECTED_MODELS
        or old_protocol["dataset"] != identities
        or old_protocol["test_protocol_sha256"] != sha256(protocol_path)
        or old_protocol["test_data_sha256"] != sha256(protocol_path.parent / "clean_test.csv")
        or old_protocol["thresholds_sha256"] != sha256(source / "thresholds.json")
        or old_thresholds["split"] != "dev"
    ):
        raise ValueError("Existing evaluation is incompatible with the frozen protocol")
    predictor = TransformerPredictor(model_run, device="cpu")
    selection = verify_selection(model_run, predictor)
    check_references(predictor.config, identities)
    if predictor.config["data_manifest_sha256"] != identities["data_manifest_sha256"]:
        raise ValueError("BamiBERT data manifest differs")
    validate_predictor_protocol(predictor, protocol)
    output = fresh_directory(args.output)
    write_json(output / "status.json", dict(status="running", stage="dev"))
    write_json(output / "models/bamibert.json", predictor.metadata)
    write_json(output / "selection.json", selection)
    dev = read_split(ROOT / "experiments/splits/augmented_v1/dev.csv")
    print("DEV: BamiBERT", flush=True)
    pred = predict_batches(predictor, list(dev.comment), args.batch_size, "Dev")
    selected, curve = select_threshold(
        *targets(dev.label), pred["aspect_scores"], pred["raw_sentiments"], predictor.default_threshold
    )
    # Check numerical portability on Dev, without changing the chosen checkpoint.
    if abs(selected["pair_micro_f1"] - selection["best"]["dev_pair_micro_f1"]) > 0.001:
        raise ValueError("Dev reproduction differs by over 0.1 percentage point; inspect before Test")
    thresholds = dict(split="dev", selections={**old_thresholds["selections"], "BamiBERT": selected})
    write_json(output / "thresholds.json", thresholds)
    threshold_hash = sha256(output / "thresholds.json")
    write_csv(output / "thresholds/bamibert.csv", curve)
    print("Frozen Dev selection:", selected, flush=True)
    del pred

    frame, ids, positions = frozen_frame(protocol_path, protocol)
    gold_cats, gold_sents = targets(frame.label)
    for row in old_rows:
        name = row["model"]
        if row["threshold"] != old_thresholds["selections"][name]["threshold"]:
            raise ValueError("Reused row has a different Dev threshold")
        verify_predictions(row, source / f"{model_slug(name)}.npz", ids, gold_cats, gold_sents)
    print("INPUT AUDIT: BamiBERT Train/Dev against frozen Test", flush=True)
    train = read_split(ROOT / "experiments/splits/augmented_v1/train.csv")
    reference = list(train.comment) + list(dev.comment)
    texts = list(frame.comment)
    reference_text_keys = {review_key(t) for t in predictor.processor.process(reference)}
    reference_token_keys = set(token_keys(predictor, reference, 128))
    audit = dict(
        text_overlap_positions=[i for i, t in enumerate(predictor.processor.process(texts)) if review_key(t) in reference_text_keys],
        token_overlap_positions=[i for i, key in enumerate(token_keys(predictor, texts, 128)) if key in reference_token_keys],
    )
    write_json(output / "input_audit.json", {**json.loads((source / "input_audit.json").read_text()), "BamiBERT": audit})
    if any(audit.values()):
        raise ValueError("Additional Train/Dev overlap; no model-specific Test filtering allowed")
    write_json(output / "status.json", dict(status="running", stage="test"))
    print(f"TEST: BamiBERT on {len(frame)} reviews", flush=True)
    started = perf_counter()
    pred = predict_batches(predictor, texts, args.batch_size, "Test")
    detected = pred["aspect_scores"] >= selected["threshold"]
    row = measure(gold_cats, gold_sents, detected, pred["raw_sentiments"])
    write_csv(output / "per_aspect/bamibert.csv", row.pop("per_aspect"))
    row.update(model="BamiBERT", run=str(model_run), samples=len(frame), threshold=selected["threshold"], checkpoint_epoch=predictor.epoch, seconds=perf_counter() - started)
    np.savez_compressed(output / "bamibert.npz", sample_ids=np.asarray(ids), gold_aspects=gold_cats,
                        gold_sentiments=gold_sents, predicted_aspects=detected,
                        raw_sentiments=pred["raw_sentiments"], aspect_scores=pred["aspect_scores"])
    verify_predictions(row, output / "bamibert.npz", ids, gold_cats, gold_sents)
    if sha256(output / "thresholds.json") != threshold_hash:
        raise ValueError("Dev threshold changed during Test inference")
    # Copy earlier artifacts verbatim; their model inference is not rerun.
    reused = {}
    for old_row in old_rows:
        slug = model_slug(old_row["model"])
        for relative in (f"{slug}.npz", f"models/{slug}.json", f"thresholds/{slug}.csv", f"per_aspect/{slug}.csv"):
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / relative, target)
            reused[relative] = sha256(target)
            if reused[relative] != sha256(source / relative):
                raise ValueError("Reused artifact changed while copying")
    rows = old_rows + [row]
    write_json(output / "benchmark.json", rows)
    write_csv(output / "scores.csv", [dict(model=r["model"], epoch=r["checkpoint_epoch"], samples=r["samples"],
        acd_micro_f1_pct=r["acd_micro_f1"] * 100, sc_gold_macro_f1_pct=r["sc_gold_macro_f1"] * 100,
        pair_micro_f1_pct=r["pair_micro_f1"] * 100, threshold=r["threshold"]) for r in rows])
    write_json(output / "protocol.json", {**old_protocol,
        "checkpoint_protocol": old_protocol["checkpoint_protocol"] + "; completed BamiBERT Dev-best checkpoint; no Test reselection",
        "thresholds_sha256": threshold_hash, "source_evaluation": str(source),
        "source_benchmark_sha256": sha256(source / "benchmark.json"), "reused_artifact_hashes": reused,
        "bamibert_dev_reproduced": selected, "source_row_positions": positions,
        "script_sha256": sha256(Path(__file__)), "figures_generated": False})
    write_json(output / "validation.json", dict(status="passed", models=7, samples=len(frame), gold_pairs=int(gold_cats.sum()),
        same_sample_ids=True, same_gold_labels=True, independent_metric_recomputation=True,
        frozen_dev_thresholds_verified=True, previous_six_predictions_reused_verbatim=True, figures_modified=False))
    (output / "README.md").write_text(
        "# Test scores: five baselines, PhoBERT and BamiBERT\n\n"
        "All seven models use the same 2,217 frozen Test reviews (6,695 gold pairs). "
        "scores.csv contains percentages; benchmark.json contains fractions. "
        "SC gold F1 is macro F1 over sentiment on gold-present aspects. Pair micro F1 measures end-to-end aspect/sentiment pairs.\n\n"
        "BamiBERT is the completed run's Dev-best checkpoint, epoch 16. Its global threshold is fixed on Dev before Test inference. "
        "The first six models reuse the prior verified predictions verbatim; every score was independently recomputed. "
        "Input audits found no Train/Dev overlap under each model's text and token preprocessing. No figures were generated.\n")
    write_json(output / "status.json", dict(status="complete", models=7, samples=len(frame), test_evaluated=True))
    print("BamiBERT ACD / SC gold / Pair (%):", [round(row[k] * 100, 4) for k in METRICS], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--base-evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--final-test", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
