"""Checkpoint-compatible network definitions; resources load on first prediction."""

import torch
from torch import nn
from torch.nn.functional import softmax

from absa.models.padding import (
    MASKED_PADDING,
    configure_padding,
    masked_softmax,
    packed_lstm,
    sequence_mask,
)
from absa.models.utils import format_predictions

EMBEDDING_DIM = 300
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


class AttentionInHtt(nn.Module):
    def __init__(self, in_features, out_features, bias=True, softmax=True):
        super().__init__()
        self.W = nn.Linear(in_features, out_features, bias)
        self.uw = nn.Linear(out_features, 1, bias=False)
        self.softmax = softmax

    def forward(self, h: torch.Tensor, mask: torch.Tensor):
        u = self.W(h)  # (batch_size, seq_len, out_features)
        u = torch.tanh(u)
        similarities = self.uw(u)  # (batch_size, seq_len, 1)
        similarities = similarities.squeeze(dim=-1)  # (batch_size, seq_len)

        # Mask the similarities
        similarities = similarities.masked_fill(~mask.bool(), -float("inf"))

        if self.softmax:
            alpha = torch.softmax(similarities, dim=-1)
            return alpha
        else:
            return similarities


def element_wise_mul(input1, input2, return_not_sum_result=False):
    output = input1 * input2.unsqueeze(2)  # Ensure correct broadcasting
    result = output.sum(dim=1)
    if return_not_sum_result:
        return result, output
    else:
        return result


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
        self.embedding_layer_fc = nn.Linear(embed_dim, embed_dim)
        self.embedding_layer_aspect_attentions = nn.ModuleList(
            [AttentionInHtt(embed_dim, embed_dim) for _ in range(self.category_num)]
        )
        self.lstm_layer_aspect_attentions = nn.ModuleList(
            [AttentionInHtt(embed_dim, embed_dim) for _ in range(self.category_num)]
        )

        self.lstm = nn.LSTM(embed_dim, embed_dim // 2, batch_first=True, bidirectional=True)
        self.dropout_after_embedding = nn.Dropout(0.2)
        self.dropout_after_lstm = nn.Dropout(0.2)

        self.category_fcs = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(embed_dim * 2, 32), nn.ReLU(), nn.Linear(32, 1))
                for _ in range(self.category_num)
            ]
        )
        self.sentiment_fc = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embed_dim * 2, 32), nn.ReLU(), nn.Linear(32, self.polarity_num)
                )
                for _ in range(self.category_num)
            ]
        )

    def forward(self, tokens, labels, mask, threshold=0.25):
        if self.padding_semantics == MASKED_PADDING:
            mask = sequence_mask(tokens, mask, self.pad_token_id)
        word_embeddings = self.word_embedder(tokens)
        word_embeddings = self.dropout_after_embedding(word_embeddings)

        embeddings = word_embeddings
        embedding_layer_category_outputs = []
        embedding_layer_sentiment_outputs = []

        for i in range(self.category_num):
            embedding_layer_aspect_attention = self.embedding_layer_aspect_attentions[i]
            alpha = embedding_layer_aspect_attention(embeddings, mask)

            category_output = element_wise_mul(embeddings, alpha)
            embedding_layer_category_outputs.append(category_output)

            category_output = category_output.unsqueeze(1)
            sentiment_alpha = torch.matmul(category_output, embeddings.transpose(1, 2)).squeeze(1)
            sentiment_alpha = (
                masked_softmax(sentiment_alpha, mask)
                if self.padding_semantics == MASKED_PADDING
                else softmax(sentiment_alpha, dim=-1)
            )
            sentiment_output = torch.matmul(sentiment_alpha.unsqueeze(1), word_embeddings).squeeze(
                1
            )
            embedding_layer_sentiment_outputs.append(sentiment_output)

        if self.padding_semantics == MASKED_PADDING:
            lstm_result = packed_lstm(self.lstm, word_embeddings, mask)
        else:
            lstm_result, _ = self.lstm(word_embeddings)
        lstm_result = self.dropout_after_lstm(lstm_result)

        lstm_layer_category_outputs = []
        lstm_layer_sentiment_outputs = []
        for i in range(self.category_num):
            lstm_layer_aspect_attention = self.lstm_layer_aspect_attentions[i]
            alpha = lstm_layer_aspect_attention(lstm_result, mask)
            category_output = element_wise_mul(lstm_result, alpha)
            lstm_layer_category_outputs.append(category_output)

            category_output = category_output.unsqueeze(1)
            sentiment_alpha = torch.matmul(category_output, lstm_result.transpose(1, 2)).squeeze(1)
            sentiment_alpha = (
                masked_softmax(sentiment_alpha, mask)
                if self.padding_semantics == MASKED_PADDING
                else softmax(sentiment_alpha, dim=-1)
            )
            sentiment_output = torch.matmul(sentiment_alpha.unsqueeze(1), lstm_result).squeeze(1)
            lstm_layer_sentiment_outputs.append(sentiment_output)

        final_category_outputs = []
        final_sentiment_outputs = []
        for i in range(self.category_num):
            fc_detect = self.category_fcs[i]
            fc_clf = self.sentiment_fc[i]
            category_output = torch.cat(
                [embedding_layer_category_outputs[i], lstm_layer_category_outputs[i]], dim=-1
            )
            final_category_output = fc_detect(category_output)
            final_category_outputs.append(final_category_output)

            sentiment_output = torch.cat(
                [embedding_layer_sentiment_outputs[i], lstm_layer_sentiment_outputs[i]], dim=-1
            )
            final_sentiment_output = fc_clf(sentiment_output)
            final_sentiment_outputs.append(final_sentiment_output)

        return format_predictions(
            final_category_outputs, final_sentiment_outputs, threshold, labels
        )


def infer_cae_wo_share(comment):
    from absa.core.inference import format_legacy_result, predict

    return format_legacy_result(predict(comment, "CAE without share"))
