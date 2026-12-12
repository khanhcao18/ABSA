"""Synthetic verification only; experimental numbers are never supplied by fixtures."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from absa.core.evaluation import targets
from experiment01.metrics import measure
from experiments.exp02_aspect_complexity.evaluation import (
    METRICS,
    classify,
    load_population,
    load_predictions,
    performance_drops,
    score_rows,
    sha256,
    verify_files,
)
from experiments.exp02_aspect_complexity.run import BASE, output_directory, run


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def frozen(tmp_path):
    labels = [
        "{BATTERY#Positive};",
        "{CAMERA#Neutral};",
        "{BATTERY#Negative};{CAMERA#Negative};",
        "{BATTERY#Neutral};{CAMERA#Neutral};",
        "{BATTERY#Positive};{CAMERA#Negative};",
        "{OTHERS};",
    ]
    frame = pd.DataFrame(
        {"comment": [f"review {i}" for i in range(7)], "label": labels + [labels[0]]}
    )
    frame.to_csv(tmp_path / "raw.csv", index=False)
    frame.iloc[:6].to_csv(tmp_path / "common.csv", index=False)
    records = [
        dict(
            sample_id=f"Test:{i}",
            source_row_position=i,
            retained=i != 6,
            review_sha256=hashlib.sha256(row.comment.encode()).hexdigest(),
            reasons=[] if i != 6 else ["prior_exclusion"],
        )
        for i, row in enumerate(frame.itertuples())
    ]
    dump(tmp_path / "ids.json", records)
    gc, gs = targets(labels)
    pc = gc.copy()
    pc[0, 0] = 0  # ACD miss must not mask SC Gold.
    ps = np.where(gs >= 0, gs, 0)
    ps[4, 0] = -1  # Detected but unresolved sentiment contributes a pair FP.
    pc[5, 0] = 1  # No-aspect review contributes only to the overall evaluation.
    common = measure(gc, gs, pc, ps)
    common.pop("per_aspect")
    models, provenance, metrics = [], [], []
    for i, rule in enumerate([0.4, "Original SVC.predict, no tuning"]):
        artifact = f"checkpoint_{i}.pth"
        (tmp_path / artifact).write_bytes(f"synthetic weights {i}".encode())
        name = f"model_{i}"
        scores = np.where(pc, 0.8, 0.2) if i == 0 else np.full(pc.shape, 0.0)
        np.savez_compressed(
            tmp_path / f"{name}.npz",
            gold_aspects=gc,
            gold_sentiments=gs,
            predicted_aspects=pc,
            raw_sentiments=ps,
            aspect_scores=scores,
            source_row_positions=np.arange(6),
        )
        models.append(
            dict(
                id=name,
                name=name,
                model_key=name,
                kind="legacy",
                metrics="metrics.json",
                predictions=f"{name}.npz",
                decision_rule=rule,
                artifacts=[dict(path=artifact, sha256=sha256(tmp_path / artifact))],
                caveat="Fixture",
            )
        )
        provenance.append(
            dict(
                model=name,
                threshold=rule,
                checkpoint=artifact,
                checkpoint_sha256=sha256(tmp_path / artifact),
            )
        )
        metrics.append(dict(common, model=name, samples=6))
    data = dict(
        csv="common.csv",
        raw_csv="raw.csv",
        sample_ids="ids.json",
        sha256=sha256(tmp_path / "common.csv"),
    )
    dump(
        tmp_path / "metrics.json",
        dict(
            models=metrics,
            checkpoint_provenance=provenance,
            data_sha256=data["sha256"],
            thresholds_tuned=False,
            subset_limit=None,
        ),
    )
    manifest = dict(
        schema_version=1,
        dataset=data,
        models=models,
        population_note="Synthetic test",
        limitations=["Synthetic fixtures are not experiment results."],
        frozen_files={p.name: sha256(p) for p in tmp_path.iterdir() if p.is_file()},
    )
    path = tmp_path / BASE / "models.json"
    dump(path, manifest)
    return tmp_path, path, manifest, gc, gs


def test_gold_grouping_absence_neutral_and_duplicates():
    gc, gs = targets(
        [
            "{BATTERY#Positive};{BATTERY#Positive};{OTHERS};",
            "{BATTERY#Negative};{CAMERA#Negative};",
            "{BATTERY#Neutral};{CAMERA#Neutral};",
            "{BATTERY#Positive};{CAMERA#Negative};",
            "{BATTERY#Neutral};{CAMERA#Positive};",
            "{OTHERS};",
        ]
    )
    groups, aspects, sentiments = classify(gc, gs)
    assert groups.tolist() == ["A", "B", "B", "C", "C", "excluded"]
    assert aspects.tolist() == [1, 2, 2, 2, 2, 0]
    assert sentiments.tolist() == [1, 1, 1, 2, 2, 0]
    with pytest.raises(ValueError, match="mâu thuẫn"):
        targets(["{BATTERY#Positive};{BATTERY#Negative};"])


def test_raw_sc_and_unresolved_pair_semantics():
    gc, gs = targets(["{BATTERY#Positive};"])
    pc, ps = np.zeros_like(gc), gs.copy()
    row = score_rows(
        dict(id="x", name="x", decision_rule=0.4), "A", np.array([True]), gc, gs, pc, ps
    )
    assert row["acd_micro_f1_pct"] == 0
    assert row["sc_gold_macro_f1_pct"] == pytest.approx(100 / 3)
    pc[0, 0], ps[0, 0] = 1, -1
    row = score_rows(
        dict(id="x", name="x", decision_rule=0.4), "A", np.array([True]), gc, gs, pc, ps
    )
    assert row["acd_micro_f1_pct"] == 100
    assert row["pair_micro_f1_pct"] == 0
    assert row["predicted_pairs"] == row["unresolved_predicted_pairs"] == 1


def test_signed_drops_and_empty_group():
    rows = [
        dict(model_id="x", model="x", group=g, samples=n, **{f"{m}_pct": value for m in METRICS})
        for g, n, value in [("A", 1, 40), ("B", 0, None), ("C", 2, 60)]
    ]
    drop = performance_drops(rows)[0]
    for m in METRICS:
        assert drop[f"{m}_drop_pp"] == -20
        assert drop[f"{m}_relative_drop_pct"] == -50
        rows[0][f"{m}_pct"] = 0
    assert performance_drops(rows)[0]["acd_micro_f1_relative_drop_pct"] is None
    for m in METRICS:
        rows[2][f"{m}_pct"] = None
    assert performance_drops(rows)[0]["acd_micro_f1_drop_pp"] is None
    gc, gs = targets(["{BATTERY#Positive};"])
    empty = score_rows(
        dict(id="x", name="x", decision_rule=0.4), "B", np.array([False]), gc, gs, gc, gs
    )
    assert empty["samples"] == 0 and empty["pair_micro_f1_pct"] is None


def test_predictions_match_overall_and_preserve_svm_decisions(frozen):
    root, _, manifest, gc, gs = frozen
    _, assignments, _, _, _ = load_population(root, manifest)
    for model in manifest["models"]:
        pc, ps, overall = load_predictions(root, model, manifest["dataset"], assignments, gc, gs)
        assert overall["gold_pairs"] == int(gc.sum())
        assert overall["unresolved_predicted_pairs"] == 1
        assert pc[5, 0] == 1 and ps[4, 0] == -1
    assert manifest["models"][1]["decision_rule"] == "Original SVC.predict, no tuning"


@pytest.mark.parametrize("mutation", ["labels", "ids", "positions", "threshold", "overall"])
def test_prediction_corruption_rejected(frozen, mutation):
    root, _, manifest, gc, gs = frozen
    _, assignments, _, _, _ = load_population(root, manifest)
    model = manifest["models"][0]
    with np.load(root / model["predictions"]) as saved:
        arrays = {k: saved[k] for k in saved.files}
    if mutation == "labels":
        arrays["gold_sentiments"][0, 0] = 1
    elif mutation == "ids":
        arrays["sample_ids"] = assignments.sample_id.to_numpy(dtype="U20")[::-1]
    elif mutation == "positions":
        arrays["source_row_positions"] = arrays["source_row_positions"][::-1]
    elif mutation == "threshold":
        arrays["aspect_scores"][0, 0] = 0.9
    else:
        metadata = json.loads((root / model["metrics"]).read_text())
        metadata["models"][0]["pair_micro_f1"] = 0.99
        dump(root / model["metrics"], metadata)
    np.savez_compressed(root / model["predictions"], **arrays)
    with pytest.raises(ValueError):
        load_predictions(root, model, manifest["dataset"], assignments, gc, gs)


def test_file_integrity_and_population_labels(frozen):
    root, _, manifest, _, _ = frozen
    verify_files(root, manifest["frozen_files"])
    frame = pd.read_csv(root / "common.csv")
    frame.loc[0, "label"] = "{BATTERY#Negative};"
    frame.to_csv(root / "common.csv", index=False)
    with pytest.raises(ValueError, match="missing or changed"):
        verify_files(root, manifest["frozen_files"])
    with pytest.raises(ValueError, match="identity or gold"):
        load_population(root, manifest)


def test_output_guard_including_symlink(tmp_path):
    with pytest.raises(ValueError, match="inside"):
        output_directory(tmp_path, Path("experiments/exp01_main/overwrite"))
    target = tmp_path / "experiments/exp01_main"
    target.mkdir(parents=True)
    (tmp_path / BASE).mkdir(parents=True)
    (tmp_path / BASE / "results").symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="inside"):
        output_directory(tmp_path, BASE / "results/overwrite")


def test_end_to_end_exports_and_no_exp1_mutation(frozen, monkeypatch):
    root, path, manifest, _, _ = frozen
    monkeypatch.setattr("experiments.exp02_aspect_complexity.run.charts", lambda *a: None)
    monkeypatch.setattr("experiments.exp02_aspect_complexity.run.report", lambda *a: None)
    output = run(root, path, BASE / "results/test")
    counts = pd.read_csv(output / "group_counts.csv").set_index("group")
    assert counts.samples.to_dict() == {"A": 2, "B": 2, "C": 1, "excluded": 1}
    assert len(pd.read_csv(output / "group_metrics.csv")) == 6
    assert len(pd.read_csv(output / "previously_excluded_from_exp1.csv")) == 1
    assert len(pd.read_csv(output / "performance_drop_A_to_C.csv")) == 2
    status = json.loads((output / "validation.json").read_text())
    assert status["status"] == "complete" and status["experiment1_inputs_unchanged"]
    verify_files(root, manifest["frozen_files"])
    with pytest.raises(ValueError, match="already exists"):
        run(root, path, BASE / "results/test")


@pytest.mark.parametrize("include_positions", [False, True])
def test_transformer_ids_raw_positions_and_saved_dev_threshold(frozen, include_positions):
    root, _, manifest, gc, gs = frozen
    _, assignments, _, _, _ = load_population(root, manifest)
    model = dict(
        manifest["models"][0], kind="transformer", model_key="phobert", training_run="saved_run"
    )
    metadata = dict(
        measure(
            gc,
            gs,
            np.load(root / model["predictions"])["predicted_aspects"],
            np.load(root / model["predictions"])["raw_sentiments"],
        ),
        model="phobert",
        samples=len(gc),
        threshold=0.4,
        checkpoint_epoch=5,
        checkpoint_sha256=model["artifacts"][0]["sha256"],
        data_sha256=manifest["dataset"]["sha256"],
    )
    dump(root / model["metrics"], metadata)
    dump(root / "saved_run/status.json", dict(status="complete", smoke=False, best_epoch=5))
    dump(root / "saved_run/best.json", dict(epoch=5, threshold=0.4))
    dump(root / "saved_run/config.json", dict(tokenizer_hashes={}))
    with np.load(root / model["predictions"]) as saved:
        arrays = {k: saved[k] for k in saved.files if k != "source_row_positions"}
    arrays["sample_ids"] = assignments.sample_id.to_numpy(dtype="U20")
    assignments["source_row_position"] += 3  # Raw positions can differ from common-Test positions.
    if include_positions:
        arrays["source_row_positions"] = assignments.source_row_position.to_numpy()
    np.savez_compressed(root / model["predictions"], **arrays)
    load_predictions(root, model, manifest["dataset"], assignments, gc, gs)
    dump(root / "saved_run/best.json", dict(epoch=5, threshold=0.5))
    with pytest.raises(ValueError, match="saved Dev threshold"):
        load_predictions(root, model, manifest["dataset"], assignments, gc, gs)
