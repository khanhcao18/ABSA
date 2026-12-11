import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import precision_recall_fscore_support

from experiment01.data import freeze_ids, text_overlap
from experiment01.metrics import measure, select_threshold


def blank(n=2):
    return np.zeros((n, 10), int), np.full((n, 10), -1, int)


def test_perfect_and_absence_not_neutral():
    gc, gs = blank()
    gc[0, 0] = 1
    gs[0, 0] = 2
    result = measure(gc, gs, gc, gs)
    assert result["pair_micro_f1"] == 1
    assert result["review_exact_match_accuracy"] == 1
    pc = gc.copy()
    pc[1, 0] = 1
    ps = gs.copy()
    ps[1, 0] = 2
    result = measure(gc, gs, pc, ps)
    assert result["pair_micro_precision"] == 0.5
    assert result["pair_micro_recall"] == 1
    assert result["review_exact_match_accuracy"] == 0.5


def test_wrong_sentiment_counts_pair_fp_and_fn():
    gc, gs = blank(1)
    gc[0, 0] = 1
    gs[0, 0] = 0
    ps = gs.copy()
    ps[0, 0] = 1
    r = measure(gc, gs, gc, ps)
    assert r["acd_micro_f1"] == 1
    assert r["pair_micro_f1"] == 0
    assert r["review_exact_match_accuracy"] == 0


def test_gold_sc_uses_unmasked_head_not_detection():
    gc, gs = blank(1)
    gc[0, :3] = 1
    gs[0, :3] = [0, 1, 2]
    pc = np.zeros_like(gc)
    r = measure(gc, gs, pc, gs)
    assert r["sc_gold_macro_f1"] == 1
    assert r["pair_micro_f1"] == 0


def test_unresolved_svm_is_false_positive_not_neutral():
    gc, gs = blank(1)
    gc[0, 0] = 1
    gs[0, 0] = 2
    r = measure(gc, gs, gc, np.full_like(gs, -1))
    assert r["predicted_pairs"] == 1
    assert r["true_positive_pairs"] == 0
    assert r["unresolved_predicted_pairs"] == 1
    assert r["sc_gold_macro_f1"] == 0


def test_hand_calculated_micro_macro_and_support():
    gc, gs = blank()
    gc[0, :2] = 1
    gs[0, :2] = [0, 1]
    gc[1, 0] = 1
    gs[1, 0] = 2
    pc, ps = blank()
    pc[0, [0, 2]] = 1
    ps[0, [0, 2]] = [0, 0]
    pc[1, 0] = 1
    ps[1, 0] = 0
    r = measure(gc, gs, pc, ps)
    assert r["acd_micro_precision"] == pytest.approx(2 / 3)
    assert r["acd_micro_recall"] == pytest.approx(2 / 3)
    assert r["acd_macro_f1"] == pytest.approx(0.1)
    assert r["pair_micro_f1"] == pytest.approx(1 / 3)
    assert r["per_aspect"][0]["support"] == 2
    assert r["per_aspect"][0]["pair_f1"] == 0.5


def test_random_acd_matches_sklearn_and_pair_set_reference():
    rng = np.random.default_rng(7)
    gc = rng.integers(0, 2, (17, 10))
    pc = rng.integers(0, 2, (17, 10))
    gs = np.where(gc, rng.integers(0, 3, gc.shape), -1)
    ps = rng.integers(-1, 3, gc.shape)
    r = measure(gc, gs, pc, ps)
    p, rec, f, _ = precision_recall_fscore_support(
        gc.ravel(), pc.ravel(), average="binary", zero_division=0
    )
    assert [r["acd_micro_precision"], r["acd_micro_recall"], r["acd_micro_f1"]] == pytest.approx(
        [p, rec, f]
    )
    gold = {(i, j, int(gs[i, j])) for i, j in zip(*np.where(gc))}
    pred = {(i, j, int(ps[i, j])) for i, j in zip(*np.where(pc))}
    assert r["pair_micro_f1"] == pytest.approx(2 * len(gold & pred) / (len(gold) + len(pred)))


def test_empty_and_validation():
    gc, gs = blank()
    r = measure(gc, gs, gc, gs)
    assert r["pair_micro_f1"] == 0
    assert r["review_exact_match_accuracy"] == 1
    with pytest.raises(ValueError):
        measure(gc, np.zeros_like(gs), gc, gs)


def test_dev_threshold_selection_matches_bruteforce_primary():
    gc, gs = blank()
    gc[0, 0] = 1
    gs[0, 0] = 0
    scores = np.full(gc.shape, 0.1)
    scores[0, 0] = 0.8
    ps = np.zeros_like(gs)
    best, rows = select_threshold(gc, gs, scores, ps, 0.4)
    assert best["pair_micro_f1"] == 1
    assert 0.1 < best["threshold"] <= 0.8
    assert best["pair_micro_f1"] == max(
        measure(gc, gs, scores >= r["threshold"], ps)["pair_micro_f1"] for r in rows
    )


def test_common_subset_unions_all_transform_collisions_and_stable_ids():
    train = pd.DataFrame({"comment": ["máy tốt"]})
    dev = pd.DataFrame({"comment": ["pin kém"]})
    test = pd.DataFrame({"comment": ["MÁY TỐT", "pin kém", "camera đẹp"]})
    reasons, audit = text_overlap(train, dev, test)
    assert set(reasons) == {0, 1}
    records = freeze_ids(test, reasons)
    assert [r["sample_id"] for r in records if r["retained"]] == ["UIT-ViSFD:Test:000002"]
    assert audit["normalized"] == [0, 1]
