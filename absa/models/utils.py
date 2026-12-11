"""Shared output conversion, retaining each checkpoint's original label order."""

import torch
from torch.nn import functional as F


def format_predictions(category_logits, sentiment_logits, threshold, labels=None):
    category_logits = torch.cat(category_logits, dim=1)
    sentiment_logits = torch.stack(sentiment_logits, dim=1)
    aspect_scores = category_logits.sigmoid()
    sentiment_scores = sentiment_logits.softmax(dim=-1)
    detected = aspect_scores >= threshold
    sentiments = sentiment_scores.argmax(dim=-1)
    output = {
        "pred_category": detected.long(),
        "pred_sentiment": sentiments.masked_fill(~detected, -1),
        "aspect_scores": aspect_scores,
        "sentiment_scores": sentiment_scores,
        "aspect_logits": category_logits,
        "sentiment_logits": sentiment_logits,
    }
    if labels is not None:
        if labels.shape != (category_logits.shape[0], 20):
            raise ValueError("Training labels must be [batch, 10 ACD + 10 SC].")
        # Preserve the original source's sum of per-aspect mean losses.
        acd_loss = category_logits.sum() * 0
        sc_loss = sentiment_logits.sum() * 0
        for i in range(10):
            acd_mask = labels[:, i] != -1
            sc_mask = labels[:, i + 10] != -1
            if acd_mask.any():
                acd_loss = acd_loss + F.binary_cross_entropy_with_logits(
                    category_logits[acd_mask, i], labels[acd_mask, i].float()
                )
            if sc_mask.any():
                sc_loss = sc_loss + F.cross_entropy(
                    sentiment_logits[sc_mask, i], labels[sc_mask, i + 10].long()
                )
        output.update(acd_loss=acd_loss, sc_loss=sc_loss, loss=acd_loss + sc_loss)
    return output
