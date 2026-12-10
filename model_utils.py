"""Shared output conversion, retaining each checkpoint's original label order."""

import torch


def format_predictions(category_logits, sentiment_logits, threshold):
    aspect_scores = torch.cat(category_logits, dim=1).sigmoid()
    sentiment_scores = torch.stack(sentiment_logits, dim=1).softmax(dim=-1)
    detected = aspect_scores >= threshold
    sentiments = sentiment_scores.argmax(dim=-1)
    return {
        "pred_category": detected.long(),
        "pred_sentiment": sentiments.masked_fill(~detected, -1),
        "aspect_scores": aspect_scores,
        "sentiment_scores": sentiment_scores,
    }
