"""Protect Dev checkpoint selection and reuse of a common Test population."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

path = Path(__file__).resolve().parents[1] / "scripts/score_bamibert.py"
spec = importlib.util.spec_from_file_location("score_bamibert", path)
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def test_no_test_files_created_without_final_flag(tmp_path):
    with pytest.raises(ValueError, match="--final-test"):
        score.run(SimpleNamespace(final_test=False, output=tmp_path / "output"))
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("change", [None, "incomplete", "epoch", "score", "smoke"])
def test_checkpoint_must_be_completed_dev_best(tmp_path, change):
    config = dict(smoke=False, selection_metric="Dev threshold-optimized pair_micro_f1")
    predictor = SimpleNamespace(epoch=2, name="bamibert", threshold=0.6, config=config, checkpoint_hash="pinned")
    status = dict(status="complete", smoke=False, completed_epochs=3, best_epoch=2)
    best = dict(epoch=2, threshold=0.6, dev_pair_micro_f1=0.85)
    history = [dict(epoch=i, val_pair_micro_f1=f) for i, f in [(1, 0.8), (2, 0.85), (3, 0.83)]]
    if change == "incomplete":
        status["status"] = "running"
    elif change == "epoch":
        predictor.epoch = 3
    elif change == "score":
        best["dev_pair_micro_f1"] = 0.9
    elif change == "smoke":
        config["smoke"] = True
    for name, value in [("config", config), ("status", status), ("best", best), ("history", history)]:
        (tmp_path / f"{name}.json").write_text(json.dumps(value))
    if change:
        with pytest.raises(ValueError, match="Dev-only best"):
            score.verify_selection(tmp_path, predictor)
    else:
        assert score.verify_selection(tmp_path, predictor)["best"]["epoch"] == 2


@pytest.mark.parametrize("change", [None, "sample_ids", "labels", "threshold", "metric"])
def test_saved_predictions_require_identical_ids_gold_and_metrics(tmp_path, change):
    ids = np.asarray(["a", "b"])
    cats = np.asarray([[1, 0], [0, 1]])
    sents = np.asarray([[0, -1], [-1, 1]])
    raw = np.asarray([[0, 0], [1, 1]])
    scores = np.asarray([[0.9, 0.1], [0.1, 0.9]])
    row = dict(model="BamiBERT", threshold=0.5, acd_micro_f1=1.0, sc_gold_macro_f1=2/3, pair_micro_f1=1.0)
    saved_ids, saved_cats = ids.copy(), cats.copy()
    if change == "sample_ids":
        saved_ids = saved_ids[::-1]
    elif change == "labels":
        saved_cats[0, 0] = 0
    elif change == "threshold":
        row["threshold"] = 1.0
    elif change == "metric":
        row["pair_micro_f1"] = 0.9
    p = tmp_path / "predictions.npz"
    np.savez(p, sample_ids=saved_ids, gold_aspects=saved_cats, gold_sentiments=sents,
             aspect_scores=scores, predicted_aspects=scores >= 0.5, raw_sentiments=raw)
    if change:
        with pytest.raises(ValueError):
            score.verify_predictions(row, p, ids, cats, sents)
    else:
        score.verify_predictions(row, p, ids, cats, sents)
