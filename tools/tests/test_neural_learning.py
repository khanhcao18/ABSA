"""A learnable input-dependent task catches functional-but-collapsed training."""

import math

import pytest
import torch

from absa.core.inference import NEURAL_MODELS
from absa.training.config import DEFAULT_LEARNING_RATE, DEFAULT_WEIGHT_DECAY
from training.models import forward, make_model, seed_everything


@pytest.mark.parametrize("key", NEURAL_MODELS)
def test_wd0_recipe_can_learn_two_distinct_aspects_from_token_content(key):
    torch.set_num_threads(1)
    seed_everything(42)
    model, module = make_model(
        dict(
            model=key,
            embedding_dim=16,
            hidden_dim=8,
            vocab_size=32,
            padding_semantics="masked-v2",
            pad_token_id=1,
        )
    )
    ids = torch.tensor([[0, 4, 5, 2, 1, 1], [0, 8, 9, 2, 1, 1]] * 4)
    mask = ids != 1
    labels = torch.zeros(8, 20)
    labels[:, 10:] = -1
    camera, battery = module.aspect2idx["CAMERA"], module.aspect2idx["BATTERY"]
    labels[::2, camera] = 1
    labels[::2, camera + 10] = module.sentiment2idx["Positive"]
    labels[1::2, battery] = 1
    labels[1::2, battery + 10] = module.sentiment2idx["Negative"]
    optimizer = torch.optim.Adam(
        model.parameters(), lr=DEFAULT_LEARNING_RATE, weight_decay=DEFAULT_WEIGHT_DECAY
    )
    model.eval()
    with torch.no_grad():
        initial_loss = float(forward(model, key, ids, mask, labels, 0.4)["loss"])
    # Preserve the original learning budget when the shared LR is reduced.
    steps = math.ceil(640 * 1e-3 / DEFAULT_LEARNING_RATE)
    for _ in range(steps):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        output = forward(model, key, ids, mask, labels, 0.4)
        output["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        output = forward(model, key, ids, mask, labels, 0.4)
    assert float(output["loss"]) < initial_loss * 0.4
    assert torch.equal(output["pred_category"], labels[:, :10].long())
    assert (output["pred_sentiment"][::2, camera] == module.sentiment2idx["Positive"]).all()
    assert (output["pred_sentiment"][1::2, battery] == module.sentiment2idx["Negative"]).all()
