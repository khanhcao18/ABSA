"""Checkpoint-compatible network definitions; resources load on first prediction."""

from torch import nn

from model_utils import format_predictions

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
    def __init__(self, word_embedder, categories, polarities):
        super().__init__()
        self.word_embedder = word_embedder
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
        word_embeddings = self.word_embedder(tokens)

        lstm_result, _ = self.lstm(word_embeddings)
        lstm_result = self.dropout_after_lstm(lstm_result)

        # Pool the LSTM output (mean pooling) for each token's hidden states
        pooled_output = lstm_result.mean(dim=1)  # batch_size * embed_size
        # print(pooled_output)
        # print(pooled_output.shape)
        final_category_outputs = []
        final_sentiment_outputs = []
        for i in range(self.category_num):
            # Category and sentiment predictions
            category_output = self.category_fcs[i](pooled_output)
            sentiment_output = self.sentiment_fc[i](pooled_output)
            final_category_outputs.append(category_output)
            final_sentiment_outputs.append(sentiment_output)

        loss = 0
        if labels is not None:
            category_labels = labels[:, : self.category_num]
            polarity_labels = labels[:, self.category_num :]

            for i in range(self.category_num):
                category_mask = category_labels[:, i] != -1  # Mask out ignored labels
                sentiment_mask = polarity_labels[:, i] != -1

                if category_mask.any():  # Only calculate if there are valid labels
                    category_temp_loss = self.category_loss(
                        final_category_outputs[i].squeeze(-1)[category_mask],
                        category_labels[:, i][category_mask],
                    )
                    loss += category_temp_loss

                if sentiment_mask.any():  # Only calculate if there are valid labels
                    sentiment_temp_loss = self.sentiment_loss(
                        final_sentiment_outputs[i][sentiment_mask],
                        polarity_labels[:, i][sentiment_mask].long(),
                    )
                    loss += sentiment_temp_loss

        # formatting output
        return format_predictions(final_category_outputs, final_sentiment_outputs, threshold)


def infer_LSTM_model(comment):
    from inference import format_legacy_result, predict

    return format_legacy_result(predict(comment, "LSTM Model"))
