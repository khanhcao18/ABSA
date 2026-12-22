"""Loss/backprop, reproducible epoch runs, leakage guards and real checkpoint evaluation."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
import torch

from absa.cli.evaluate_trained import checked_frame, evaluate, reference_frame
from absa.cli.plot_training import plot_runs
from absa.core.inference import NEURAL_MODELS, get_tokenizer
from training.data import derive_splits, ensure_disjoint, read_split
from training.engine import train_neural
from training.models import choose_device, forward, make_model, seed_everything


@pytest.mark.parametrize("key", NEURAL_MODELS)
def test_all_architectures_expose_finite_losses_and_take_real_optimizer_steps(key):
    seed_everything(7)
    config = dict(model=key, embedding_dim=16, hidden_dim=8, vocab_size=64, freeze_embeddings=False)
    model, module = make_model(config)
    ids = torch.tensor([[0, 2, 3, 4, 1, 1], [0, 4, 5, 6, 1, 1]])
    labels = torch.zeros(2, 20)
    labels[:, 10:] = -1
    labels[:, 0] = 1
    labels[:, 10] = module.sentiment2idx["Neutral"]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    before = model.category_fcs[0][0].weight.detach().clone()
    output = forward(model, key, ids, ids != 1, labels, NEURAL_MODELS[key].threshold)
    assert output["loss"].requires_grad
    assert torch.isfinite(output["acd_loss"]) and torch.isfinite(output["sc_loss"])
    assert output["sc_loss"] > 0
    output["loss"].backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
    assert torch.isfinite(norm)
    optimizer.step()
    assert not torch.equal(before, model.category_fcs[0][0].weight)
    model.eval()
    with torch.no_grad():
        no_labels = forward(model, key, ids, ids != 1, None, 0.4)
        with_labels = forward(model, key, ids, ids != 1, labels, 0.4)
    assert torch.equal(no_labels["pred_category"], with_labels["pred_category"])
    assert torch.equal(no_labels["sentiment_scores"], with_labels["sentiment_scores"])


@pytest.mark.parametrize("key", NEURAL_MODELS)
def test_absent_sentiments_are_ignored_without_nan_loss(key):
    model, _ = make_model(dict(model=key, embedding_dim=8, hidden_dim=4, vocab_size=32))
    labels = torch.zeros(2, 20)
    labels[:, 10:] = -1
    ids = torch.tensor([[0, 3, 2, 1], [0, 4, 2, 1]])
    output = forward(model, key, ids, ids != 1, labels, 0.4)
    assert output["sc_loss"].item() == 0
    output["loss"].backward()
    assert torch.isfinite(output["loss"])


@pytest.fixture(scope="module", params=list(NEURAL_MODELS))
def trained_run(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("actual-training")
    pd.DataFrame(
        {
            "comment": [
                "Camera chụp đẹp",
                "Pin dùng rất lâu",
                "Máy chạy không mượt",
                "Giá hơi cao",
            ],
            "label": [
                "{CAMERA#Positive};",
                "{BATTERY#Positive};",
                "{PERFORMANCE#Negative};",
                "{PRICE#Negative};",
            ],
        }
    ).to_csv(root / "train.csv", index=False)
    pd.DataFrame(
        {
            "comment": ["Màn hình rõ nét", "Bộ nhớ quá ít"],
            "label": ["{SCREEN#Positive};", "{STORAGE#Negative};"],
        }
    ).to_csv(root / "dev.csv", index=False)
    tokenizer = get_tokenizer()
    config = dict(
        model=request.param,
        train=str(root / "train.csv"),
        dev=str(root / "dev.csv"),
        output=str(root / "first"),
        embedding_dim=8,
        hidden_dim=4,
        vocab_size=tokenizer.vocab_size if request.param == "LSTM + Attention" else len(tokenizer),
        freeze_embeddings=False,
        epochs=2,
        batch_size=2,
        learning_rate=0.003,
        weight_decay=0.0,
        sentiment_weight=1,
        clip_norm=5,
        threshold=0.4,
        selection_metric="acd_per_aspect_positive_macro_f1",
        device="cpu",
        seed=42,
        threads=1,
        deterministic=True,
        max_tokens=128,
        quiet=True,
        save_every=1,
        smoke=True,
    )
    from training import engine

    seen = []
    real_read = engine.read_split

    def record_read(path):
        seen.append(Path(path).name)
        assert Path(path).name != "Test.csv"
        return real_read(path)

    with patch("training.engine.read_split", side_effect=record_read):
        first = train_neural(config.copy(), tokenizer)
    assert seen == ["train.csv", "dev.csv"]
    second_config = dict(config, output=str(root / "second"))
    second = train_neural(second_config, tokenizer)
    return root, first, second


def test_actual_logs_best_epoch_and_reproducible_weights(trained_run):
    root, first, second = trained_run
    assert len(first) == len(second) == 2
    assert [r["train_loss"] for r in first] == [r["train_loss"] for r in second]
    saved = torch.load(root / "first/best.pt", weights_only=True, map_location="cpu")
    repeated = torch.load(root / "second/best.pt", weights_only=True, map_location="cpu")
    assert saved["config"]["padding_semantics"] == "masked-v2"
    assert saved["config"]["pad_token_id"] == 1
    assert saved["config"]["training_profile"] == "neural-wd0-v1"
    assert saved["config"]["optimizer_config"]["weight_decay"] == 0.0
    assert "absa/models/padding.py" in saved["config"]["source_hashes"]
    assert any(
        Path(path).as_posix().endswith("absa/training/config.py")
        for path in saved["config"]["source_hashes"]
    )
    assert "learning_diagnostics" in first[0]
    assert first[0]["learning_diagnostics"]["embedding_norm_ratio"] > 0.9
    best = max(first, key=lambda r: r["selection_value"])
    assert saved["epoch"] == best["epoch"]
    assert saved["selection_value"] == best["selection_value"]
    assert all(
        torch.equal(value, repeated["model_state_dict"][key])
        for key, value in saved["model_state_dict"].items()
    )
    assert (root / "first/epoch_0002.pt").is_file()
    assert len(pd.read_csv(root / "first/history.csv")) == 2
    assert len(pd.read_csv(root / "first/batches.csv")) == 6
    assert json.loads((root / "first/status.json").read_text())["test_evaluated"] is False


@pytest.mark.parametrize(
    "patience, acd_scores, stopped_epoch, best_epoch, early_stopped",
    [
        # Ties count as no improvement; epoch 6 resets patience. The later gain
        # at epoch 12 must never be evaluated once five bad epochs have passed.
        (5, [70, 71, 71, 70, 69, 72, 72, 71, 70, 69, 68, 90], 11, 6, True),
        (0, [70, 71, 71, 70, 69, 72, 72, 71, 70, 69, 68, 90], 12, 12, False),
        (5, [70, 71, 71, 70, 69], 5, 2, False),
    ],
)
def test_early_stopping_uses_acd_and_preserves_best_and_last(
    trained_run, monkeypatch, patience, acd_scores, stopped_epoch, best_epoch, early_stopped
):
    from training import engine

    root, _, _ = trained_run
    config = json.loads((root / "first/config.json").read_text())
    output = root / f"early-stop-{patience}-{len(acd_scores)}"
    config.update(
        output=str(output), epochs=len(acd_scores), patience=patience, smoke=False, save_every=0
    )
    real_pass = engine.run_pass
    evaluated_epochs = []

    def controlled_dev(*args, **kwargs):
        result = real_pass(*args, **kwargs)
        optimizer, epoch = args[6:8]
        if optimizer is None:
            evaluated_epochs.append(epoch)
            result["acd_per_aspect_positive_macro_f1"] = acd_scores[epoch - 1]
            # Neither improving sentiment F1 nor decreasing loss should reset
            # patience when the selected metric is ACD F1.
            result["sc_end_to_end_three_polarities_macro_f1"] = 50 + epoch
            result["loss"] = 20 - epoch
        return result

    monkeypatch.setattr(engine, "run_pass", controlled_dev)
    history = engine.train_neural(config, get_tokenizer())
    assert len(history) == stopped_epoch
    assert evaluated_epochs == list(range(1, stopped_epoch + 1))
    best = torch.load(output / "best.pt", weights_only=True, map_location="cpu")
    last = torch.load(output / "last.pt", weights_only=True, map_location="cpu")
    assert best["epoch"] == best_epoch
    assert best["selection_value"] == acd_scores[best_epoch - 1]
    assert best["config"]["patience"] == patience
    assert json.loads((output / "best.json").read_text())["epoch"] == best_epoch
    assert last["epoch"] == stopped_epoch
    assert "optimizer_state_dict" in last
    assert len(pd.read_csv(output / "history.csv")) == stopped_epoch
    assert len(json.loads((output / "history.json").read_text())) == stopped_epoch
    status = json.loads((output / "status.json").read_text())
    assert status["status"] == "complete"
    assert status["early_stopped"] is early_stopped
    assert status["epochs"] == stopped_epoch
    assert status["requested_epochs"] == len(acd_scores)
    assert status["test_evaluated"] is False


def test_checkpoint_can_be_evaluated_and_actual_curves_exported(trained_run):
    root, _, _ = trained_run
    args = argparse.Namespace(
        run=root / "first",
        svm_dir=None,
        checkpoint="best.pt",
        data=root / "dev.csv",
        split="dev",
        final_test=False,
        output=root / "dev_result.json",
        train_reference=None,
        dev_reference=None,
        device="cpu",
        threads=1,
        batch_size=2,
        quiet=True,
        exclude_overlap=False,
    )
    result = evaluate(args)
    assert result["samples"] == 2 and result["evaluation_kind"] == "full_disjoint_split"
    assert "acd_per_aspect_positive_macro_f1" in result
    files = plot_runs([root / "first"], root / "plots")
    assert len(files) == 4 and all(Path(p).stat().st_size > 100 for p in files)


def test_final_test_access_requires_explicit_flag_before_loading_data():
    args = argparse.Namespace(split="test", final_test=False)
    with pytest.raises(ValueError, match="reserved for final"):
        evaluate(args)


def test_original_splits_not_mutated_and_transformed_duplicates_grouped(tmp_path):
    source = tmp_path / "original.csv"
    frame = pd.DataFrame(
        {
            "comment": [
                "Camera đẹp!",
                "CAMERA đẹp",
                "Pin rất bền",
                "Giá quá cao",
                "Màn hình sáng",
                "Bộ nhớ ít",
            ],
            "label": ["{GENERAL#Positive};"] * 6,
        }
    )
    frame.to_csv(source, index=False)
    original = source.read_bytes()
    result = derive_splits(source, tmp_path / "split", fraction=0.33, seed=2)
    assert source.read_bytes() == original and not result["original_dev_available"]
    left, right = read_split(tmp_path / "split/train.csv"), read_split(tmp_path / "split/dev.csv")
    from absa.core.preprocessing import preprocess_svm

    ensure_disjoint(left, right, preprocess_svm)
    assert result["rows"]["train"] + result["rows"]["dev"] == 6
    with pytest.raises(ValueError, match="new/empty"):
        derive_splits(source, tmp_path / "split")


def test_leakage_guard_and_explicit_filtered_subset():
    reference = pd.DataFrame({"comment": ["Camera đẹp!"], "label": ["{CAMERA#Positive};"]})
    heldout = pd.DataFrame(
        {
            "comment": ["camera đẹp", "Pin rất tốt"],
            "label": ["{CAMERA#Positive};", "{BATTERY#Positive};"],
        }
    )
    with pytest.raises(ValueError, match="Data leakage"):
        checked_frame(heldout, [reference], "SVM")
    filtered, positions = checked_frame(heldout, [reference], "SVM", True)
    assert positions == [0] and filtered.comment.tolist() == ["Pin rất tốt"]
    assert len(heldout) == 2


def test_unavailable_explicit_accelerator_fails_clearly():
    with patch("torch.cuda.is_available", return_value=False):
        with pytest.raises(ValueError, match="unavailable"):
            choose_device("cuda")


def test_changed_reference_cannot_hide_training_overlap(tmp_path):
    path = tmp_path / "changed_train.csv"
    pd.DataFrame({"comment": ["Different review"], "label": ["{GENERAL#Positive};"]}).to_csv(
        path, index=False
    )
    with pytest.raises(ValueError, match="hash differs"):
        reference_frame(path, {"sha256": "0" * 64})
