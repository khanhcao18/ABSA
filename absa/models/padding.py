"""Versioned padding behavior shared by the four neural baselines.

No layers or state-dict entries are added. Historical checkpoints explicitly use
legacy-v1; new training runs record masked-v2 and the tokenizer's padding ID.
"""

import torch
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

LEGACY_PADDING = "legacy-v1"
MASKED_PADDING = "masked-v2"


def configure_padding(embedding, semantics, pad_token_id):
    if semantics not in (LEGACY_PADDING, MASKED_PADDING):
        raise ValueError(f"Unsupported neural padding semantics: {semantics}")
    if semantics == MASKED_PADDING:
        if (
            isinstance(pad_token_id, bool)
            or not isinstance(pad_token_id, int)
            or not 0 <= pad_token_id < embedding.num_embeddings
        ):
            raise ValueError("pad_token_id must identify a row in the embedding vocabulary.")
        embedding.padding_idx = pad_token_id
        with torch.no_grad():
            embedding.weight[pad_token_id].zero_()


def sequence_mask(tokens, mask, pad_token_id):
    """Validate the nonempty right-padded sequences required by packed LSTMs."""
    if tokens.ndim != 2 or not all(tokens.shape):
        raise ValueError("Neural inputs must be a nonempty [batch, sequence] tensor.")
    if mask is None:
        mask = tokens.ne(pad_token_id)
    if mask.shape != tokens.shape or mask.device != tokens.device:
        raise ValueError("Attention mask must have the same shape and device as input IDs.")
    if not ((mask == 0) | (mask == 1)).all():
        raise ValueError("Attention mask must contain only zero or one.")
    mask = mask.bool()
    if not mask.any(dim=1).all():
        raise ValueError("Each neural input must contain at least one non-padding token.")
    if ((~mask[:, :-1]) & mask[:, 1:]).any():
        raise ValueError("Neural baselines require right padding without holes in the mask.")
    return mask


def packed_lstm(lstm, embeddings, mask):
    """Exclude padding from both recurrent directions; restore the caller's shape."""
    packed = pack_padded_sequence(
        embeddings,
        mask.sum(dim=1).detach().cpu(),
        batch_first=True,
        enforce_sorted=False,
    )
    output, _ = lstm(packed)
    output, _ = pad_packed_sequence(output, batch_first=True, total_length=embeddings.shape[1])
    return output


def masked_softmax(logits, mask, dim=-1):
    # The final mask makes padding weights exactly zero, including an all-masked
    # row when this helper is used alone. Model inputs reject empty sequences.
    logits = logits.masked_fill(~mask.bool(), torch.finfo(logits.dtype).min)
    return logits.softmax(dim=dim).masked_fill(~mask.bool(), 0.0)
