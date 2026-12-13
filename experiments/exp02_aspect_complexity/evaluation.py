"""Read-only validation and scoring; no model loading, training, or threshold search."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from absa.core.evaluation import targets
from absa.paths import historical_source_matches, resolve_path
from experiment01.metrics import measure, validate

METRICS = ("acd_micro_f1", "sc_gold_macro_f1", "pair_micro_f1")
GROUPS = {
    "A": "Single aspect",
    "B": "Multiple aspects, same sentiment",
    "C": "Multiple aspects, different sentiments",
}


def sha256(path):
    with resolve_path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(resolve_path(path).read_text(encoding="utf-8"))


def verify_files(root, frozen):
    for relative, expected in frozen.items():
        path = resolve_path(relative, root)
        if not path.is_file() or sha256(path) != expected:
            if historical_source_matches(relative, expected, root):
                continue
            raise ValueError(f"Frozen Experiment 1 input missing or changed: {relative}")
    return len(frozen)


def classify(gc, gs):
    """Only gold labels determine group; absent=-1 is never a sentiment."""
    gc, gs, _, _ = validate(gc, gs, gc, gs)
    counts = gc.sum(axis=1)
    sentiments = np.array([len(set(row[present])) for row, present in zip(gs, gc)])
    groups = np.full(len(gc), "excluded", dtype="<U8")
    groups[counts == 1] = "A"
    groups[(counts > 1) & (sentiments == 1)] = "B"
    groups[(counts > 1) & (sentiments > 1)] = "C"
    return groups, counts, sentiments


def load_population(root, manifest):
    data = manifest["dataset"]
    frame = pd.read_csv(resolve_path(data["csv"], root), keep_default_na=False)
    raw = pd.read_csv(resolve_path(data["raw_csv"], root), keep_default_na=False)
    records = read_json(resolve_path(data["sample_ids"], root))
    retained = [r for r in records if r["retained"]]
    if len(records) != len(raw) or len(retained) != len(frame):
        raise ValueError("Frozen Test and retained sample IDs have different populations")
    ids = np.array([r["sample_id"] for r in retained])
    positions = np.array([r["source_row_position"] for r in retained])
    if len(set(ids)) != len(ids) or len(set(positions)) != len(positions):
        raise ValueError("Duplicate sample identity")
    if any(p < 0 or p >= len(raw) for p in positions):
        raise ValueError("Invalid raw source position")
    for i, (row, record) in enumerate(zip(frame.itertuples(index=False), retained)):
        original = raw.iloc[positions[i]]
        if (
            hashlib.sha256(row.comment.encode()).hexdigest() != record["review_sha256"]
            or row.comment != original.comment
            or row.label != original.label
        ):
            raise ValueError(f"Frozen Test row identity or gold labels changed at {i}")
    gc, gs = targets(frame.label)
    groups, counts, sentiments = classify(gc, gs)
    assignments = pd.DataFrame(
        {
            "test_row_position": np.arange(len(frame)),
            "sample_id": ids,
            "source_row_position": positions,
            "aspect_count": counts,
            "distinct_sentiment_count": sentiments,
            "group": groups,
            "exclusion_reason": np.where(groups == "excluded", "no_supported_aspect", ""),
            "gold_label": frame.label,
        }
    )
    return frame, assignments, gc, gs, records


def load_predictions(root, model, dataset, assignments, gc, gs):
    """Validate identity, stored decisions and overall Exp1 metrics before stratifying."""
    metadata = read_json(resolve_path(model["metrics"], root))
    if metadata["data_sha256"] != dataset["sha256"]:
        raise ValueError(f"Test data hash differs for {model['name']}")
    if model["kind"] == "legacy":
        if metadata["thresholds_tuned"] or metadata["subset_limit"] is not None:
            raise ValueError("Expected untuned full-population legacy evaluation")
        recorded = next(m for m in metadata["models"] if m["model"] == model["model_key"])
        provenance = next(
            p for p in metadata["checkpoint_provenance"] if p["model"] == model["model_key"]
        )
        if provenance["threshold"] != model["decision_rule"]:
            raise ValueError("Legacy decision rule changed")
        expected = provenance.get("artifact_hashes", {})
        if "checkpoint_sha256" in provenance:
            expected = {Path(provenance["checkpoint"]).name: provenance["checkpoint_sha256"]}
        if {Path(a["path"]).name: a["sha256"] for a in model["artifacts"]} != expected:
            raise ValueError("Legacy checkpoint provenance differs")
    elif model["kind"] == "transformer":
        recorded = metadata
        run = root / model["training_run"]
        status, best, config = (
            read_json(run / n) for n in ("status.json", "best.json", "config.json")
        )
        if status["status"] != "complete" or status["smoke"]:
            raise ValueError("Expected a complete non-smoke Transformer run")
        if (
            metadata["model"] != model["model_key"]
            or metadata["threshold"] != model["decision_rule"]
            or best["threshold"] != model["decision_rule"]
            or best["epoch"] != metadata["checkpoint_epoch"]
            or status["best_epoch"] != best["epoch"]
            or metadata["checkpoint_sha256"] != model["artifacts"][0]["sha256"]
        ):
            raise ValueError("Transformer checkpoint, best epoch, or saved Dev threshold differs")
        for filename, digest in config["tokenizer_hashes"].items():
            if sha256(run / "tokenizer" / filename) != digest:
                raise ValueError("Saved Transformer tokenizer changed")
    else:
        raise ValueError(f"Unsupported prediction kind: {model['kind']}")
    with np.load(resolve_path(model["predictions"], root), allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    if not np.array_equal(arrays["gold_aspects"], gc) or not np.array_equal(
        arrays["gold_sentiments"], gs
    ):
        raise ValueError(f"Prediction gold labels or row order differ for {model['name']}")
    if model["kind"] == "legacy":
        if not np.array_equal(arrays.get("source_row_positions"), np.arange(len(gc))):
            raise ValueError("Expected common-Test row positions in saved legacy predictions")
    elif "source_row_positions" in arrays:
        if not np.array_equal(arrays["source_row_positions"], assignments.source_row_position):
            raise ValueError("Transformer raw-source row positions are misaligned")
    if "sample_ids" in arrays:
        if not np.array_equal(arrays["sample_ids"], assignments.sample_id.to_numpy()):
            raise ValueError("Prediction sample IDs are misaligned")
    elif model["kind"] != "legacy":
        raise ValueError("Transformer predictions must include sample IDs")
    pc, ps = arrays["predicted_aspects"], arrays["raw_sentiments"]
    validate(gc, gs, pc, ps)
    scores = arrays["aspect_scores"]
    if scores.shape != gc.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid stored aspect scores")
    rule = model["decision_rule"]
    # SVM uses its archived SVC.predict decisions, including boundary ties.
    if isinstance(rule, (int, float)) and not np.array_equal(scores >= rule, pc):
        raise ValueError("Stored decisions do not reproduce the Experiment 1 threshold")
    overall = measure(gc, gs, pc, ps)
    if recorded["samples"] != len(gc) or any(
        not np.isclose(overall[k], recorded[k], rtol=0, atol=1e-12) for k in METRICS
    ):
        raise ValueError(f"Overall metrics do not reproduce Experiment 1: {model['name']}")
    return pc, ps, overall


def score_rows(model, group, mask, gc, gs, pc, ps):
    count = int(mask.sum())
    result = measure(gc[mask], gs[mask], pc[mask], ps[mask]) if count else None
    row = dict(model_id=model["id"], model=model["name"], group=group, samples=count)
    row.update({f"{k}_pct": result[k] * 100 if result else None for k in METRICS})
    row.update(
        gold_pairs=int(gc[mask].sum()),
        predicted_pairs=int(pc[mask].sum()),
        true_positive_pairs=result["true_positive_pairs"] if result else None,
        unresolved_predicted_pairs=int((pc[mask].astype(bool) & (ps[mask] < 0)).sum()),
        decision_rule=model["decision_rule"],
    )
    return row


def performance_drops(rows):
    """Signed A minus C in percentage points; negative means improvement on C."""
    frame = pd.DataFrame(rows)
    drops = []
    for model_id in frame.model_id.unique():
        selected = frame[frame.model_id == model_id].set_index("group")
        a, c = selected.loc["A"], selected.loc["C"]
        row = dict(
            model_id=model_id, model=a.model, samples_A=int(a.samples), samples_C=int(c.samples)
        )
        for metric in METRICS:
            av, cv = a[f"{metric}_pct"], c[f"{metric}_pct"]
            defined = pd.notna(av) and pd.notna(cv)
            row[f"{metric}_A_pct"] = av if pd.notna(av) else None
            row[f"{metric}_C_pct"] = cv if pd.notna(cv) else None
            row[f"{metric}_drop_pp"] = av - cv if defined else None
            row[f"{metric}_relative_drop_pct"] = (av - cv) / av * 100 if defined and av else None
        drops.append(row)
    return drops
