"""Gold complexity grouping excludes absent slots and preserves every Test review."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

path = Path(__file__).resolve().parents[1] / "scripts/rerun_aspect_complexity.py"
spec = importlib.util.spec_from_file_location("rerun_aspect_complexity", path)
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def test_gold_group_partition_including_zero_and_neutral_labels():
    cats = np.asarray([[0, 0, 0], [0, 1, 0], [1, 0, 1], [1, 1, 1], [1, 0, 1]])
    sentiments = np.asarray([[-1, -1, -1], [-1, 1, -1], [2, -1, 2], [0, 0, 0], [0, -1, 1]])
    groups, zero = score.gold_groups(cats, sentiments)
    assert np.flatnonzero(zero).tolist() == [0]
    assert np.flatnonzero(groups["A"]).tolist() == [1]
    assert np.flatnonzero(groups["B"]).tolist() == [2, 3]
    assert np.flatnonzero(groups["C"]).tolist() == [4]


@pytest.mark.parametrize("bad_sentiment", [-1, 3])
def test_present_aspect_requires_a_valid_gold_sentiment(bad_sentiment):
    with pytest.raises(ValueError, match="Invalid gold"):
        score.gold_groups([[1]], [[bad_sentiment]])


def test_subgroup_f1_is_checked_independently():
    cats = np.asarray([[1, 0], [0, 1]])
    sentiments = np.asarray([[0, -1], [-1, 1]])
    raw = np.asarray([[0, 1], [2, 1]])
    metrics = dict(acd_micro_f1=1.0, sc_gold_macro_f1=2/3, pair_micro_f1=1.0)
    score.independent_check(metrics, cats, sentiments, cats.astype(bool), raw)
    metrics["pair_micro_f1"] = 0.9
    with pytest.raises(ValueError, match="disagrees"):
        score.independent_check(metrics, cats, sentiments, cats.astype(bool), raw)
