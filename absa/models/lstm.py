"""Checkpoint-compatible network definitions; resources load on first prediction."""

from torch import nn

from absa.models.padding import (
    MASKED_PADDING,
    configure_padding,
    packed_lstm,
    sequence_mask,
)
from absa.models.utils import format_predictions

aspect2idx = {
    "CAMERA": 0,
    "FEATURES": 1,
    "BATTERY": 2,
    "PERFORMANCE": 3,
    "DESIGN": 4,
    "GENERAL": 5,
    "PRICE": 6,
    "SCREEN": 7,
    "SER&ACC": 8,
    "STORAGE": 9,
}
sentiment2idx = {"Positive": 2, "Neutral": 1, "Negative": 0}
num_aspect = len(aspect2idx)
idx2aspect = {v: k for k, v in aspect2idx.items()}
idx2sentiment = {v: k for k, v in sentiment2idx.items()}


class Cae(nn.Module):
    def __init__(
        self,
        word_embedder,
        categories,
        polarities,
        *,
        padding_semantics=MASKED_PADDING,
        pad_token_id=1,
    ):
        super().__init__()
        self.word_embedder = word_embedder
        self.padding_semantics = padding_semantics
        self.pad_token_id = pad_token_id
        configure_padding(self.word_embedder, padding_semantics, pad_token_id)
        self.category_num = len(categories)
        self.polarity_num = len(polarities)
        self.category_loss = nn.BCEWithLogitsLoss()
        self.sentiment_loss = nn.CrossEntropyLoss(ignore_index=-1)

        embed_dim = word_embedder.embedding_dim

        self.lstm = nn.LSTM(embed_dim, embed_dim // 2, batch_first=True, bidirectional=True)
        self.dropout_after_lstm = nn.Dropout(0.5)

        self.category_fcs = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(embed_dim, 32), nn.ReLU(), nn.Linear(32, 1))
                for _ in range(self.category_num)
            ]
        )
        self.sentiment_fc = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(embed_dim, 32), nn.ReLU(), nn.Linear(32, self.polarity_num))
                for _ in range(self.category_num)
            ]
        )

    def forward(self, tokens, labels, mask, threshold=0.4):
        if self.padding_semantics == MASKED_PADDING:
            mask = sequence_mask(tokens, mask, self.pad_token_id)
        word_embeddings = self.word_embedder(tokens)

        if self.padding_semantics == MASKED_PADDING:
            lstm_result = packed_lstm(self.lstm, word_embeddings, mask)
        else:
            lstm_result, _ = self.lstm(word_embeddings)
        lstm_result = self.dropout_after_lstm(lstm_result)

        if self.padding_semantics == MASKED_PADDING:
            pooled_output = (lstm_result * mask.unsqueeze(-1)).sum(dim=1)
            pooled_output = pooled_output / mask.sum(dim=1, keepdim=True)
        else:
            pooled_output = lstm_result.mean(dim=1)
        final_category_outputs = []
        final_sentiment_outputs = []
        for i in range(self.category_num):
            # Category and sentiment predictions
            category_output = self.category_fcs[i](pooled_output)
            sentiment_output = self.sentiment_fc[i](pooled_output)
            final_category_outputs.append(category_output)
            final_sentiment_outputs.append(sentiment_output)

        return format_predictions(
            final_category_outputs, final_sentiment_outputs, threshold, labels
        )


def infer_LSTM_model(comment):
    from absa.core.inference import format_legacy_result, predict

    return format_legacy_result(predict(comment, "LSTM Model"))
