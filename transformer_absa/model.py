"""A common full-fine-tuning ABSA head for RoBERTa-family encoders."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel


class TransformerABSA(nn.Module):
    def __init__(self, encoder, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.acd = nn.Linear(encoder.config.hidden_size, 10)
        self.sc = nn.Linear(encoder.config.hidden_size, 30)

    @classmethod
    def pretrained(cls, identifier, revision, dropout=0.1, cache_dir=None):
        encoder = AutoModel.from_pretrained(
            identifier,
            revision=revision,
            cache_dir=cache_dir,
            trust_remote_code=False,
            add_pooling_layer=False,
            attn_implementation="eager",
            torch_dtype=torch.float32,
        )
        return cls(encoder, dropout)

    @classmethod
    def from_saved_config(cls, path, dropout=0.1):
        config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        encoder = AutoModel.from_config(
            config, add_pooling_layer=False, attn_implementation="eager"
        )
        return cls(encoder, dropout)

    def forward(self, input_ids, attention_mask, gold_aspects=None, gold_sentiments=None):
        hidden = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask, return_dict=True
        ).last_hidden_state
        # Same pooling in all baselines: mean of non-padding tokens, including special tokens.
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        representation = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        representation = self.dropout(representation)
        aspect_logits = self.acd(representation)
        sentiment_logits = self.sc(representation).reshape(-1, 10, 3)
        result = dict(aspect_logits=aspect_logits, sentiment_logits=sentiment_logits)
        if gold_aspects is not None:
            aspect_loss = F.binary_cross_entropy_with_logits(aspect_logits, gold_aspects.float())
            valid = gold_aspects.bool() & (gold_sentiments >= 0)
            sentiment_loss = (
                F.cross_entropy(sentiment_logits[valid], gold_sentiments[valid].long())
                if valid.any()
                else sentiment_logits.sum() * 0
            )
            result.update(aspect_loss=aspect_loss, sentiment_loss=sentiment_loss)
        return result
