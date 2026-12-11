"""Canonical metrics. Scores are fractions; absent is -1, never Neutral (2)."""

import numpy as np
from sklearn.metrics import f1_score

from absa.models.svm import ASPECTS


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def prf(tp, predicted, gold):
    return dict(
        precision=ratio(tp, predicted), recall=ratio(tp, gold), f1=ratio(2 * tp, predicted + gold)
    )


def validate(gc, gs, pc, ps):
    arrays = [np.asarray(a) for a in (gc, gs, pc, ps)]
    if not arrays[0].ndim == 2 or arrays[0].shape[1] != 10:
        raise ValueError("Expected [reviews, ten aspects] canonical arrays")
    if any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("Shapes differ")
    gc, gs, pc, ps = arrays
    if not all(np.isin(a, [0, 1]).all() for a in (gc, pc)):
        raise ValueError("Aspect indicators must be binary")
    if not all(np.isin(a, [-1, 0, 1, 2]).all() for a in (gs, ps)):
        raise ValueError("Sentiments must be absent=-1 or Positive=0, Negative=1, Neutral=2")
    if not np.array_equal(gs >= 0, gc.astype(bool)):
        raise ValueError("Gold absence and sentiment labels disagree")
    return gc.astype(bool), gs, pc.astype(bool), ps


def measure(gc, gs, pc, raw_ps):
    """raw_ps is the SC head decision for every aspect, before ACD masking.

    Detected SVM aspects whose SC head predicts -1 are unresolved predictions:
    they contribute a pair FP, and never count as Neutral or a correct pair.
    """
    gc, gs, pc, raw_ps = validate(gc, gs, pc, raw_ps)
    acd = prf(int((gc & pc).sum()), int(pc.sum()), int(gc.sum()))
    correct = gc & pc & (gs == raw_ps) & (raw_ps >= 0)
    pair = prf(int(correct.sum()), int(pc.sum()), int(gc.sum()))
    per_aspect = []
    for j, name in enumerate(ASPECTS):
        detection = prf(int((gc[:, j] & pc[:, j]).sum()), int(pc[:, j].sum()), int(gc[:, j].sum()))
        joint = prf(int(correct[:, j].sum()), int(pc[:, j].sum()), int(gc[:, j].sum()))
        per_aspect.append(
            dict(
                aspect=name,
                support=int(gc[:, j].sum()),
                **{"acd_" + k: v for k, v in detection.items()},
                **{"pair_" + k: v for k, v in joint.items()},
            )
        )
    sc = (
        float(f1_score(gs[gc], raw_ps[gc], labels=[0, 1, 2], average="macro", zero_division=0))
        if gc.any()
        else 0.0
    )
    exact = np.all(gc == pc, axis=1) & np.all(~gc | (gs == raw_ps), axis=1)
    return dict(
        acd_micro_precision=acd["precision"],
        acd_micro_recall=acd["recall"],
        acd_micro_f1=acd["f1"],
        acd_macro_f1=float(np.mean([r["acd_f1"] for r in per_aspect])),
        sc_gold_macro_f1=sc,
        pair_micro_precision=pair["precision"],
        pair_micro_recall=pair["recall"],
        pair_micro_f1=pair["f1"],
        review_exact_match_accuracy=float(exact.mean()),
        gold_pairs=int(gc.sum()),
        predicted_pairs=int(pc.sum()),
        true_positive_pairs=int(correct.sum()),
        unresolved_predicted_pairs=int((pc & (raw_ps < 0)).sum()),
        per_aspect=per_aspect,
    )


def select_threshold(gc, gs, aspect_scores, raw_ps, default):
    """One global threshold/model, chosen on Dev only. Fixed quantile recipe.

    Quantiles 0..1 at increments .01, plus recorded default and all/none
    boundaries. Ties: pair F1, ACD micro F1, distance to default, lower threshold.
    """
    if not np.isfinite(aspect_scores).all():
        raise ValueError("Nonfinite aspect scores")
    low, high = float(aspect_scores.min()), float(aspect_scores.max())
    epsilon = max(1e-7, (high - low) * 1e-7)
    candidates = sorted(
        set(
            [float(v) for v in np.quantile(aspect_scores, np.linspace(0, 1, 101))]
            + [float(default), low - epsilon, high + epsilon]
        )
    )
    rows = []
    for threshold in candidates:
        pc = aspect_scores >= threshold
        tp = int((gc.astype(bool) & pc & (gs == raw_ps) & (raw_ps >= 0)).sum())
        pair = prf(tp, int(pc.sum()), int(gc.sum()))
        acd = prf(int((gc.astype(bool) & pc).sum()), int(pc.sum()), int(gc.sum()))
        rows.append(dict(threshold=threshold, pair_micro_f1=pair["f1"], acd_micro_f1=acd["f1"]))
    best = max(
        rows,
        key=lambda r: (
            r["pair_micro_f1"],
            r["acd_micro_f1"],
            -abs(r["threshold"] - default),
            -r["threshold"],
        ),
    )
    return best, rows
