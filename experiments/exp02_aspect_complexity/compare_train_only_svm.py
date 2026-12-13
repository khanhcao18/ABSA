"""Evaluate the existing Train-only SVM and export a separate seven-model comparison."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from absa.core.evaluation import SENTIMENT_INDEX
from absa.models.svm import SENTIMENTS, load_svm
from absa.paths import resolve_path
from experiments.exp02_aspect_complexity.evaluation import (
    GROUPS,
    METRICS,
    load_population,
    load_predictions,
    performance_drops,
    read_json,
    score_rows,
    sha256,
    verify_files,
)
from experiments.exp02_aspect_complexity.reporting import display, markdown_table
from experiments.exp02_aspect_complexity.run import BASE, ROOT, output_directory, save_json
from experiments.exp02_aspect_complexity.train_only_svm_charts import render_charts
from training.data import ensure_disjoint, read_split, transform_for

DECISION_RULE = "Saved SVC.predict; no threshold tuning or probability argmax"


def validate_bundle(root, directory):
    metadata = read_json(directory / "metadata.json")
    if metadata["origin"] != "reconstructed_train_only":
        raise ValueError(
            "Expected the existing reconstructed Train-only SVM, not original artifacts"
        )
    frozen = {
        str((directory / "metadata.json").relative_to(root)): sha256(directory / "metadata.json")
    }
    for filename, expected in metadata["hashes"].items():
        frozen[str((directory / filename).relative_to(root))] = expected
    for split, spec in metadata["datasets"].items():
        path = resolve_path(spec["path"], root)
        if not path.is_file() or sha256(path) != spec["sha256"]:
            raise ValueError(f"Train-only SVM recorded {split} data changed")
        if len(read_split(path)) != spec["rows"]:
            raise ValueError(f"Train-only SVM recorded {split} row count changed")
        frozen[spec["path"]] = spec["sha256"]
    verify_files(root, frozen)
    return metadata, frozen


def predict_svm(model, vectorizer, texts, batch_size, progress=None):
    """Preserve SVC.predict, map raw output labels, and never mask SC by ACD."""
    if batch_size < 1 or not texts:
        raise ValueError("A positive batch size and nonempty reviews are required")
    aspects, sentiments, margins = [], [], []
    preprocess = transform_for("SVM")
    for start in range(0, len(texts), batch_size):
        features = vectorizer.transform([preprocess(t) for t in texts[start : start + batch_size]])
        decisions = np.asarray(model.predict(features))
        if decisions.shape != (features.shape[0], 20):
            raise ValueError("Expected 20 saved SVM decisions per review")
        if (
            not np.isin(decisions[:, :10], [0, 1]).all()
            or not np.isin(decisions[:, 10:], [-1, 0, 1, 2]).all()
        ):
            raise ValueError("Unexpected SVM output label")
        raw = decisions[:, 10:]
        canonical = np.full(raw.shape, -1, dtype=int)
        for index, label in SENTIMENTS.items():
            canonical[raw == index] = SENTIMENT_INDEX[label]
        aspects.append(decisions[:, :10].astype(int))
        sentiments.append(canonical)
        margins.append(
            np.column_stack([e.decision_function(features) for e in model.estimators_[:10]])
        )
        if progress:
            progress(min(start + batch_size, len(texts)), len(texts))
    return np.concatenate(aspects), np.concatenate(sentiments), np.concatenate(margins)


def compare_svm_rows(old_rows, new_rows):
    old = {row["group"]: row for row in old_rows}
    changes = []
    for row in new_rows:
        previous = old[row["group"]]
        if previous["samples"] != row["samples"]:
            raise ValueError("Original and Train-only SVM populations differ")
        change = dict(group=row["group"], samples=row["samples"])
        for metric in METRICS:
            a, b = previous[f"{metric}_pct"], row[f"{metric}_pct"]
            change[f"{metric}_original_pct"] = a
            change[f"{metric}_train_only_pct"] = b
            change[f"{metric}_change_pp"] = b - a if a is not None and b is not None else None
        changes.append(change)
    return changes


def write_report(output, overall, group_rows, side_by_side, changes, drops, protocol):
    titles = ["ACD Micro F1", "SC Gold F1", "PAIR Micro F1"]

    def table(rows):
        return markdown_table(
            ["Model", "Group", "Reviews", *titles],
            [
                [r["model"], r["group"], r["samples"], *[display(r[f"{m}_pct"]) for m in METRICS]]
                for r in rows
            ],
        )

    count_rows = [
        [g, description, protocol["group_counts"][g]] for g, description in GROUPS.items()
    ]
    text = (
        "# Experiment 2: separate comparison with the existing Train-only SVM\n\n"
        "Only the SVM is replaced in this comparison. No model was retrained, no threshold was\n"
        "tuned, and the original Experiment 1 and Experiment 2 results remain unchanged.\n\n"
        "## Population and inference\n\n"
        f"The same {protocol['common_test_samples']:,} frozen Test reviews are used. "
        f"The same {protocol['excluded_no_aspect']} reviews without a supported gold aspect remain "
        "outside A/B/C but contribute to overall scores, exactly as before. The seven original\n"
        "raw-Test exclusions are preserved. Raw sample IDs, order, gold labels and groups match\n"
        "the original Experiment 2 run.\n\n"
        + markdown_table(["Group", "Definition", "Reviews"], count_rows)
        + "\n\nThe SVM is loaded from `artifacts/svm-probability`: the saved BoW vectorizer and\n"
        "20 fitted RBF SVCs, C=10 and gamma=0.01, with Train-only probability calibration.\n"
        "Both ACD and SC use **SVC.predict**, including unresolved SC=-1. Probability argmax\n"
        "and a probability threshold of 0.5 are never substituted. SC Gold uses the raw\n"
        "sentiment predictions before ACD masking. Original SVM labels are remapped to the\n"
        "canonical Positive=0, Negative=1, Neutral=2; absent/unresolved=-1.\n\n"
        "The bundle hashes and recorded Train/Test hashes are checked. The entire current\n"
        "common Test is checked for overlap with the recorded Train under normalized text\n"
        "and the original SVM preprocessing; both checks passed with zero overlaps.\n\n"
        "The other six models reuse exactly their archived predictions and thresholds. All\n"
        "seven original-model overall metrics and all original group metrics were reproduced\n"
        "before the SVM replacement.\n\n"
        "## Overall revised comparison\n\nAll scores are percentages (0–100).\n\n"
        + table(overall)
        + "\n\n## Revised scores by aspect complexity\n\n"
        + table(group_rows)
        + "\n\n## Original SVM versus Train-only SVM\n\n"
        "The original SVM remains a contaminated diagnostic, not an independent benchmark.\n\n"
        + table(side_by_side)
        + "\n\nSigned changes below are Train-only minus original, in percentage points. A negative\n"
        "value means the Train-only variant has a lower score. This comparison changes both\n"
        "the training procedure and calibration configuration; it does not quantify a causal\n"
        "effect of leakage alone.\n\n"
        + markdown_table(
            ["Group", "ACD change (pp)", "SC Gold change (pp)", "PAIR change (pp)"],
            [[r["group"], *[display(r[f"{m}_change_pp"]) for m in METRICS]] for r in changes],
        )
        + "\n\n## A-to-C performance drops\n\nDrop = F1(A) − F1(C), in percentage points. Negative means C is higher.\n\n"
        + markdown_table(
            ["Model", "ACD drop (pp)", "SC Gold drop (pp)", "PAIR drop (pp)"],
            [[r["model"], *[display(r[f"{m}_drop_pp"]) for m in METRICS]] for r in drops],
        )
        + "\n\n## Interpretation limits\n\n"
        + "\n\n".join(protocol["limitations"])
        + "\n\n## Files\n\n"
        "`overall_metrics.csv` and `group_metrics.csv` contain the updated seven-model comparison.\n"
        "`svm_original_vs_train_only.csv` and `svm_change_vs_original.csv` retain the explicit\n"
        "original/new SVM comparison. `performance_drop_A_to_C.csv` contains signed drops.\n"
        "`svm_train_only_predictions.npz` contains the actual newly computed predictions.\n"
        "`charts/` contains dark and academic line figures plus original/new SVM bar charts,\n"
        "in PNG 300 dpi and editable SVG. `protocol.json`, `source_manifest.json` and\n"
        "`validation.json` record input hashes, unchanged sources and checks. A run is complete\n"
        "only when `validation.json` reports `status: complete`.\n"
    )
    (output / "REPORT.md").write_text(text, encoding="utf-8")


def run_comparison(baseline, directory, requested, batch_size=32):
    output = output_directory(ROOT, requested)
    if batch_size < 1:
        raise ValueError("batch-size must be positive")
    baseline_status = read_json(baseline / "validation.json")
    if baseline_status["status"] != "complete":
        raise ValueError("Expected a completed original Experiment 2 run")
    manifest = read_json(baseline / "source_manifest.json")
    frozen = deepcopy(manifest["frozen_files"])
    for path in baseline.rglob("*"):
        if path.is_file():
            frozen[str(path.relative_to(ROOT))] = sha256(path)
    metadata, svm_frozen = validate_bundle(ROOT, directory)
    frozen.update(svm_frozen)
    frozen[str(Path(__file__).relative_to(ROOT))] = sha256(Path(__file__))
    for source in (ROOT / BASE).glob("*.py"):
        frozen[str(source.relative_to(ROOT))] = sha256(source)
    verify_files(ROOT, frozen)
    frame, assignments, gc, gs, _ = load_population(ROOT, manifest)
    old_assignments = pd.read_csv(baseline / "group_assignments.csv", keep_default_na=False)
    if not assignments.equals(old_assignments):
        raise ValueError("Group assignment or row identities differ from original Experiment 2")
    masks = {g: assignments.group.to_numpy() == g for g in GROUPS}
    train = read_split(resolve_path(metadata["datasets"]["train"]["path"]))
    ensure_disjoint(train, frame, transform_for("SVM"))
    print(
        "Verified the same Test/groups and zero normalized/SVM-preprocessed Train overlaps.",
        flush=True,
    )
    original_groups, original_overall, predictions = [], [], {}
    for spec in manifest["models"]:
        pc, ps, _ = load_predictions(ROOT, spec, manifest["dataset"], assignments, gc, gs)
        predictions[spec["id"]] = (pc, ps)
        original_groups.extend(
            score_rows(spec, g, mask, gc, gs, pc, ps) for g, mask in masks.items()
        )
        original_overall.append(score_rows(spec, "overall", np.ones(len(gc), bool), gc, gs, pc, ps))
    previous = pd.read_csv(baseline / "group_metrics.csv").set_index(["model_id", "group"])
    for row in original_groups:
        recorded = previous.loc[(row["model_id"], row["group"])]
        if recorded.samples != row["samples"] or any(
            not np.isclose(
                recorded[f"{m}_pct"], row[f"{m}_pct"], atol=1e-10, rtol=0, equal_nan=True
            )
            for m in METRICS
        ):
            raise ValueError("Original Experiment 2 group metrics were not reproduced")
    if metadata["datasets"]["test"]["sha256"] != sha256(
        resolve_path(manifest["dataset"]["raw_csv"])
    ):
        raise ValueError("The SVM and Experiment 2 refer to different raw Test sets")
    model, vectorizer, loaded_metadata = load_svm(str(directory))
    if loaded_metadata != metadata:
        raise ValueError("SVM bundle metadata changed during loading")
    model.n_jobs = 1

    def progress(done, total):
        if done % (batch_size * 16) == 0 or done == total:
            print(f"Train-only SVM inference: {done}/{total}", flush=True)

    with threadpool_limits(limits=1):
        pc, ps, margins = predict_svm(model, vectorizer, list(frame.comment), batch_size, progress)
    new_spec = deepcopy(next(m for m in manifest["models"] if m["id"] == "svm"))
    new_spec.update(
        name="SVM (Train only)",
        kind="train_only_svm",
        decision_rule=DECISION_RULE,
        artifacts=[
            dict(path=str((directory / n).relative_to(ROOT)), sha256=h)
            for n, h in metadata["hashes"].items()
        ],
        predictions=str((output / "svm_train_only_predictions.npz").relative_to(ROOT)),
        metrics=str((output / "overall_metrics.csv").relative_to(ROOT)),
        caveat="Existing Train-only reconstruction; no fitting during this comparison",
    )
    updated_models = [new_spec if spec["id"] == "svm" else spec for spec in manifest["models"]]
    predictions["svm"] = pc, ps
    group_rows, overall = [], []
    for spec in updated_models:
        pred, raw_sc = predictions[spec["id"]]
        group_rows.extend(
            score_rows(spec, g, mask, gc, gs, pred, raw_sc) for g, mask in masks.items()
        )
        overall.append(score_rows(spec, "overall", np.ones(len(gc), bool), gc, gs, pred, raw_sc))
    old_svm = [
        dict(r, model="SVM original (contaminated diagnostic)")
        for r in [*original_overall, *original_groups]
        if r["model_id"] == "svm"
    ]
    new_svm = [r for r in [*overall, *group_rows] if r["model_id"] == "svm"]
    changes = compare_svm_rows(old_svm, new_svm)
    drops = performance_drops(group_rows)
    verify_files(ROOT, frozen)
    output.mkdir(parents=True)
    np.savez_compressed(
        output / "svm_train_only_predictions.npz",
        gold_aspects=gc,
        gold_sentiments=gs,
        predicted_aspects=pc,
        raw_sentiments=ps,
        aspect_scores=margins,
        sample_ids=assignments.sample_id.to_numpy(dtype="U"),
        source_row_positions=assignments.source_row_position.to_numpy(),
    )
    for name, rows in {
        "group_metrics": group_rows,
        "overall_metrics": overall,
        "performance_drop_A_to_C": drops,
        "svm_original_vs_train_only": [*old_svm, *new_svm],
        "svm_change_vs_original": changes,
        "group_assignments": assignments,
    }.items():
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)
    for name in ["group_counts.csv", "excluded_samples.csv", "gold_support_by_aspect.csv"]:
        (output / name).write_bytes((baseline / name).read_bytes())
    protocol = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        common_test_samples=len(gc),
        group_counts={g: int(m.sum()) for g, m in masks.items()},
        excluded_no_aspect=int((assignments.group == "excluded").sum()),
        trained=False,
        thresholds_tuned=False,
        probability_argmax_used=False,
        svm_bundle=str(directory.relative_to(ROOT)),
        svm_train_rows=len(train),
        normalized_and_svm_preprocessed_train_test_overlaps=0,
        decision_rule=DECISION_RULE,
        metrics="experiment01.metrics.measure; SC Gold fixed macro labels [0,1,2] before ACD masking",
        other_six_models="Exact archived Experiment 1 predictions, thresholds and checkpoints unchanged",
        comparison="Separate replacement comparison; original SVM scores remain in original results",
        limitations=[
            "The new SVM was fitted on all 7,786 official Train reviews; PhoBERT/BAmBERT use a derived Train/Dev split. The training allocations are different, so this is not a fully controlled retraining benchmark.",
            "Training membership of preserved original neural checkpoints remains unverified. Replacing SVM does not establish independent holdout provenance for those models.",
            "The original/new SVM variants also differ in probability calibration configuration. Their score difference cannot isolate the causal effect of Train/Test leakage alone.",
            "Aspect-complexity groups differ in sentiment and aspect support; signed changes are descriptive, without a causal or statistical significance claim. The common Test has been reused for evaluation; no tuning was performed here.",
        ],
    )
    source_manifest = dict(
        baseline=str(baseline.relative_to(ROOT)),
        dataset=manifest["dataset"],
        frozen_files=frozen,
        svm_metadata=metadata,
        models=updated_models,
    )
    save_json(output / "source_manifest.json", source_manifest)
    save_json(output / "protocol.json", protocol)
    render_charts(output, group_rows, changes, protocol)
    write_report(output, overall, group_rows, [*old_svm, *new_svm], changes, drops, protocol)
    verify_files(ROOT, frozen)
    save_json(
        output / "validation.json",
        dict(
            status="complete",
            retrained=False,
            test_threshold_tuning=False,
            protected_files_verified_before_and_after=len(frozen),
            protected_files_unchanged=True,
            group_assignments_identical=True,
            original_metrics_reproduced=True,
            other_six_models_unchanged=True,
            svm_predict_decisions_preserved=True,
            train_test_text_overlap_checks_passed=True,
            source_manifest_sha256=sha256(output / "source_manifest.json"),
            output_hashes={
                str(p.relative_to(output)): sha256(p)
                for p in output.rglob("*")
                if p.is_file() and ".matplotlib" not in p.parts
            },
        ),
    )
    print(f"Saved separate comparison: {output}", flush=True)
    print(
        pd.DataFrame(overall)[["model", *[f"{m}_pct" for m in METRICS]]]
        .round(3)
        .to_string(index=False)
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASE / "results/run_01")
    parser.add_argument("--svm-dir", type=Path, default=Path("data/artifacts/svm-probability"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=BASE
        / "results"
        / datetime.now(timezone.utc).strftime("svm_train_only_%Y%m%dT%H%M%S%fZ"),
    )
    args = parser.parse_args()
    run_comparison(
        (ROOT / args.baseline).resolve(),
        resolve_path(args.svm_dir),
        args.output,
        args.batch_size,
    )


if __name__ == "__main__":
    main()
