import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import BertTokenizerFast, RobertaConfig, RobertaModel

from absa.core.evaluation import targets
from experiment01.metrics import measure
from training.data import sha256
from transformer_absa import engine
from transformer_absa.data import overlap_positions
from transformer_absa.model import TransformerABSA
from transformer_absa.predictor import TransformerPredictor
from transformer_absa.preprocessing import TextProcessor


def tiny_encoder():
    return RobertaModel(
        RobertaConfig(
            vocab_size=24,
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
            max_position_embeddings=40,
            pad_token_id=0,
            bos_token_id=2,
            eos_token_id=3,
            attn_implementation="eager",
        ),
        add_pooling_layer=False,
    )


def test_shapes_masked_losses_and_nonzero_gradients():
    torch.manual_seed(42)
    model = TransformerABSA(tiny_encoder(), dropout=0)
    ids = torch.tensor([[2, 5, 6, 3, 0], [2, 8, 3, 0, 0]])
    gc = torch.zeros(2, 10)
    gs = torch.full((2, 10), -1)
    gc[0, 0] = 1
    gs[0, 0] = 2  # Neutral is a valid sentiment, not absence.
    out = model(ids, (ids != 0).long(), gc, gs)
    assert out["aspect_logits"].shape == (2, 10)
    assert out["sentiment_logits"].shape == (2, 10, 3)
    expected = torch.nn.functional.cross_entropy(
        out["sentiment_logits"][0, 0].unsqueeze(0), torch.tensor([2])
    )
    assert torch.allclose(out["sentiment_loss"], expected)
    loss = out["aspect_loss"] + out["sentiment_loss"]
    loss.backward()
    assert model.encoder.encoder.layer[0].attention.self.query.weight.grad.norm() > 0
    assert torch.isfinite(loss)


def test_no_valid_sentiments_is_differentiable_zero():
    model = TransformerABSA(tiny_encoder())
    out = model(
        torch.tensor([[2, 5, 3]]), torch.ones(1, 3), torch.zeros(1, 10), torch.full((1, 10), -1)
    )
    assert out["sentiment_loss"] == 0
    (out["aspect_loss"] + out["sentiment_loss"]).backward()
    assert torch.isfinite(model.acd.weight.grad).all()


def test_padding_is_excluded_from_mean_pooling():
    model = TransformerABSA(tiny_encoder(), dropout=0).eval()
    with torch.no_grad():
        first = model(torch.tensor([[2, 5, 3]]), torch.ones(1, 3))
        padded = model(torch.tensor([[2, 5, 3, 0, 0]]), torch.tensor([[1, 1, 1, 0, 0]]))
    assert torch.allclose(first["aspect_logits"], padded["aspect_logits"], atol=1e-6)


def test_raw_preprocessing_keeps_negation_emoji_punctuation_and_case(tmp_path):
    processor = TextProcessor("raw_nfc", tmp_path / "cache.sqlite")
    text = "Pin KHÔNG tốt 😡!!!"
    assert processor.process([text]) == [text]
    assert processor.process([text], use_cache=False) == [text]
    with pytest.raises(ValueError):
        TextProcessor("vncorenlp_wseg", tmp_path / "other.sqlite")


def test_new_input_duplicates_detected_without_dropping_rows():
    assert overlap_positions(["máy tốt"], ["khác chữ"], ["same"], ["same"]) == [0]
    assert overlap_positions(["máy tốt"], ["MÁY TỐT"], ["x"], ["y"]) == [0]


def test_canonical_target_encoding_and_metric_compatibility():
    gc, gs = targets(["{BATTERY#Neutral};", "{CAMERA#Negative};"])
    assert gs[0, 0] == 2 and gs[0, 1] == -1
    result = measure(gc, gs, gc, gs)
    assert result["pair_micro_f1"] == 1


@pytest.fixture
def tiny_training(tmp_path, monkeypatch):
    vocabulary = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "pin",
        "tốt",
        "rất",
        "camera",
        "kém",
        "không",
    ]
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(vocabulary) + "\n")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=False)
    original = engine.AutoTokenizer.from_pretrained
    monkeypatch.setattr(
        engine.AutoTokenizer,
        "from_pretrained",
        lambda name, *a, **kw: tokenizer if name == "unit-tiny" else original(name, *a, **kw),
    )
    monkeypatch.setattr(
        TransformerABSA,
        "pretrained",
        classmethod(
            lambda cls, identifier, revision, dropout, cache_dir: cls(tiny_encoder(), dropout)
        ),
    )
    train = tmp_path / "train.csv"
    dev = tmp_path / "dev.csv"
    pd.DataFrame(
        {
            "comment": ["pin tốt", "pin rất tốt", "pin tốt", "pin rất tốt"],
            "label": ["{BATTERY#Positive};"] * 4,
        }
    ).to_csv(train, index=False)
    pd.DataFrame(
        {"comment": ["camera kém", "camera rất kém"], "label": ["{CAMERA#Negative};"] * 2}
    ).to_csv(dev, index=False)
    a = tmp_path / "a"
    a.mkdir()
    (a / "dataset_audit.json").write_text(
        json.dumps(
            {
                "split_hashes": {
                    s: {"sha256": sha256(p)} for s, p in [("train", train), ("dev", dev)]
                }
            }
        )
    )
    (a / "protocol.json").write_text("{}")
    (a / "sample_ids.json").write_text("[]")
    config = dict(
        model_name="bamibert",
        pretrained_model="unit-tiny",
        revision="unit",
        train=str(train),
        dev=str(dev),
        experiment_a=str(a),
        epochs=2,
        learning_rate=1e-3,
        batch_size=1,
        gradient_accumulation_steps=3,
        max_length=16,
        weight_decay=0.01,
        warmup_ratio=0.1,
        sentiment_loss_weight=1.0,
        dropout=0.1,
        clip_norm=1.0,
        seed=42,
        device="cpu",
        threads=1,
        patience=0,
        gradient_checkpointing=False,
        strict_determinism=True,
        allow_large_model=False,
        resume=None,
        smoke=True,
        train_limit=4,
        dev_limit=2,
        quiet=True,
        vncorenlp_dir=None,
        text_cache=str(tmp_path / "text.sqlite"),
        hf_cache=str(tmp_path / "hf"),
    )
    return config


def test_real_tiny_training_checkpoint_reload_and_partial_accumulation(tiny_training, tmp_path):
    config = dict(tiny_training, output=str(tmp_path / "full"))
    history = engine.train(config)
    assert len(history) == 2
    # 4 microbatches, accumulate 3 -> 2 updates/epoch including final partial group.
    assert history[-1]["optimizer_updates"] == 4
    verification = json.loads((Path(config["output"]) / "training_verification.json").read_text())
    assert verification["nonzero_encoder_gradients"] and verification["encoder_optimizer_updated"]
    predictor = TransformerPredictor(config["output"])
    output = predictor.predict(["pin tốt"], 1)
    assert output["aspect_scores"].shape == (1, 10)
    assert output["sentiment_scores"].shape == (1, 10, 3)
    assert np.isfinite(output["aspect_scores"]).all()


def write_training_manifest(config, tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            dict(
                dataset_id="augmented-test-v1",
                files={f"{s}.csv": sha256(config[s]) for s in ("train", "dev")},
                rows={s: len(pd.read_csv(config[s])) for s in ("train", "dev")},
            )
        )
    )
    return path


def test_versioned_training_manifest_allows_new_data_and_records_provenance(
    tiny_training, tmp_path
):
    manifest = write_training_manifest(tiny_training, tmp_path)
    historical = Path(tiny_training["experiment_a"]) / "dataset_audit.json"
    historical_bytes = historical.read_bytes()
    reference = json.loads(historical_bytes)
    reference["split_hashes"]["train"]["sha256"] = "historical-train-hash"
    historical.write_text(json.dumps(reference))
    with pytest.raises(ValueError, match="frozen Experiment 1A"):
        engine.validate_split_identity(tiny_training)
    config = dict(
        tiny_training,
        output=str(tmp_path / "augmented"),
        data_manifest=str(manifest),
        learning_rate=3e-4,
        patience=5,
    )
    history = engine.train(config)
    assert len(history) == 2
    output = Path(config["output"])
    assert (output / "data_manifest.json").read_bytes() == manifest.read_bytes()
    saved = torch.load(output / "best.pt", weights_only=True, map_location="cpu")
    assert saved["config"]["learning_rate"] == 3e-4
    assert saved["config"]["patience"] == 5
    assert saved["config"]["dataset_id"] == "augmented-test-v1"
    assert saved["config"]["data_manifest_sha256"] == sha256(manifest)
    assert saved["config"]["actual_train_samples"] == 4
    assert saved["config"]["actual_dev_samples"] == 2
    assert historical.read_text() == json.dumps(reference)
    predictor = TransformerPredictor(output)
    from transformer_absa.evaluation import audit_training_test_overlap

    paths = {s: config[s] for s in ("train", "dev")}
    clean = pd.DataFrame({"comment": ["không kém"]})
    assert audit_training_test_overlap(predictor, paths, clean)["test_overlap_positions"] == []
    collision = pd.DataFrame({"comment": ["pin tốt"]})
    assert audit_training_test_overlap(predictor, paths, collision)["test_overlap_positions"] == [0]


def test_bert_patience_five_resets_on_pair_f1_improvement(tiny_training, tmp_path, monkeypatch):
    scores = [0.1, 0.2, 0.2, 0.1, 0.2, 0.3, 0.3, 0.2, 0.2, 0.1, 0.2, 0.9]
    original = engine.development
    called = 0

    def controlled_dev(*args, **kwargs):
        nonlocal called
        value = original(*args, **kwargs)
        value["metrics"]["pair_micro_f1"] = scores[called]
        called += 1
        return value

    monkeypatch.setattr(engine, "development", controlled_dev)
    output = tmp_path / "early-stopping"
    engine.train(
        dict(
            tiny_training,
            output=str(output),
            epochs=len(scores),
            patience=5,
            learning_rate=3e-4,
            smoke=False,
        )
    )
    assert called == 11
    best = torch.load(output / "best.pt", weights_only=True, map_location="cpu")
    last = torch.load(output / "last.pt", weights_only=True, map_location="cpu")
    assert best["epoch"] == 6
    assert last["epoch"] == 11
    assert last["bad_epochs"] == 5
    status = json.loads((output / "status.json").read_text())
    assert status["early_stopped"] is True
    assert status["completed_epochs"] == 11
    assert status["test_evaluated"] is False


def test_resume_rejects_changed_manifest_even_with_identical_csvs(
    tiny_training, tmp_path, monkeypatch
):
    manifest = write_training_manifest(tiny_training, tmp_path)
    original = engine.development
    called = 0

    def interrupt(*args, **kwargs):
        nonlocal called
        called += 1
        if called == 2:
            raise RuntimeError("intentional interruption")
        return original(*args, **kwargs)

    output = tmp_path / "interrupted-manifest"
    config = dict(tiny_training, data_manifest=str(manifest))
    with monkeypatch.context() as context:
        context.setattr(engine, "development", interrupt)
        with pytest.raises(RuntimeError, match="intentional interruption"):
            engine.train(dict(config, output=str(output)))
    changed = json.loads(manifest.read_text())
    changed["dataset_id"] = "different-protocol"
    manifest.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="Resume data manifest changed"):
        engine.train(
            dict(config, output=str(tmp_path / "wrong-resume"), resume=str(output / "last.pt"))
        )


@pytest.mark.parametrize("padding,workers", [(False, 0), (True, 0), (True, 2)])
def test_interrupted_epoch_resume_matches_uninterrupted_weights(
    tiny_training, tmp_path, monkeypatch, padding, workers
):
    tiny_training = dict(tiny_training, dynamic_padding=padding, num_workers=workers)
    full = tmp_path / "full"
    engine.train(dict(tiny_training, output=str(full)))
    original = engine.development
    count = 0

    def fail_second(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("intentional interruption after first saved epoch")
        return original(*args, **kwargs)

    interrupted = tmp_path / "interrupted"
    with monkeypatch.context() as context:
        context.setattr(engine, "development", fail_second)
        with pytest.raises(RuntimeError, match="intentional interruption"):
            engine.train(dict(tiny_training, output=str(interrupted)))
    resumed = tmp_path / "resumed"
    engine.train(dict(tiny_training, output=str(resumed), resume=str(interrupted / "last.pt")))
    expected = torch.load(full / "last.pt", weights_only=True, map_location="cpu")
    actual = torch.load(resumed / "last.pt", weights_only=True, map_location="cpu")
    assert actual["optimizer_updates"] == expected["optimizer_updates"] == 4
    assert all(
        torch.equal(tensor, actual["model_state_dict"][name])
        for name, tensor in expected["model_state_dict"].items()
    )


def test_no_overwrite(tiny_training, tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    (output / "keep.txt").write_text("keep")
    with pytest.raises(ValueError, match="new/empty"):
        engine.train(dict(tiny_training, output=str(output)))
    assert (output / "keep.txt").read_text() == "keep"


def test_latency_percentiles_are_batch_percentiles():
    from transformer_absa.evaluation import timing_summary

    result = timing_summary(
        [
            dict(seconds=0.001, samples=2),
            dict(seconds=0.002, samples=2),
            dict(seconds=0.003, samples=1),
        ]
    )
    assert result["batch_median_ms"] == 2
    assert result["batch_p95_ms"] == pytest.approx(2.9)
    assert result["amortized_ms_per_review"] == pytest.approx(1.2)


def test_final_test_explicit_guard_and_smoke_rejection(tmp_path):
    from types import SimpleNamespace

    from absa.cli.evaluate_transformer import run

    with pytest.raises(ValueError, match="final-test"):
        run(SimpleNamespace(final_test=False))
    torch.save({"config": {"smoke": True}}, tmp_path / "best.pt")
    with pytest.raises(ValueError, match="Smoke checkpoints"):
        run(SimpleNamespace(final_test=True, run=tmp_path))


def test_common_protocol_rejects_changed_test_labels(tmp_path):
    from transformer_absa.evaluation import frozen_frame

    parent = tmp_path / "a"
    parent.mkdir()
    common = tmp_path / "b"
    common.mkdir()
    frame = pd.DataFrame({"comment": ["pin tốt"], "label": ["{BATTERY#Positive};"]})
    frame.to_csv(parent / "clean_test.csv", index=False)
    frame.to_csv(common / "clean_test.csv", index=False)
    (parent / "sample_ids.json").write_text(
        json.dumps([dict(sample_id="test:0", retained=True, source_row_position=0)])
    )
    protocol = dict(
        experiment_a=str(parent),
        parent_manifest_sha256=sha256(parent / "sample_ids.json"),
        source_clean_test_sha256=sha256(parent / "clean_test.csv"),
        retained_parent_positions=[0],
        retained_ids=["test:0"],
    )
    actual, ids, positions = frozen_frame(common / "audit.json", protocol)
    assert ids == ["test:0"] and positions == [0]
    actual["label"] = "{BATTERY#Neutral};"
    actual.to_csv(common / "clean_test.csv", index=False)
    with pytest.raises(ValueError, match="labels differ"):
        frozen_frame(common / "audit.json", protocol)


def test_segmenter_instances_share_jvm_and_round_trip_emojis(tmp_path, monkeypatch):
    import os
    import sys
    from types import SimpleNamespace

    import transformer_absa.preprocessing as preprocessing

    root = tmp_path / "vncore"
    for name in [
        "VnCoreNLP-1.2.jar",
        "models/wordsegmenter/vi-vocab",
        "models/wordsegmenter/wordsegmenter.rdr",
    ]:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"unit fixture only")
    starts = []

    class FakeSegmenter:
        def __init__(self, **kwargs):
            starts.append(True)
            os.chdir(kwargs["save_dir"])

        def word_segment(self, text):
            return [text]

    monkeypatch.setitem(sys.modules, "py_vncorenlp", SimpleNamespace(VnCoreNLP=FakeSegmenter))
    monkeypatch.setattr(preprocessing, "_SEGMENTERS", {})
    before = Path.cwd()
    text = "Pin không tốt 😡!!! 👩‍💻"
    first = TextProcessor("vncorenlp_wseg", tmp_path / "one.sqlite", root)
    second = TextProcessor("vncorenlp_wseg", tmp_path / "two.sqlite", root)
    assert first.process([text], use_cache=False) == [text]
    assert second.process([text], use_cache=False) == [text]
    assert len(starts) == 1 and Path.cwd() == before


def test_dynamic_padding_preserves_model_outputs_and_targets():
    from transformer_absa.data import dynamic_collate

    model = TransformerABSA(tiny_encoder(), dropout=0).eval()
    ids = torch.tensor([[2, 5, 3, 0, 0, 0], [2, 6, 7, 3, 0, 0]])
    mask = (ids != 0).long()
    aspects = torch.zeros(2, 10)
    sentiments = torch.full((2, 10), -1)
    aspects[0, 0] = 1
    sentiments[0, 0] = 2
    trimmed = dynamic_collate(list(zip(ids, mask, aspects, sentiments)))
    assert trimmed[0].shape == (2, 4)
    assert torch.equal(trimmed[2], aspects) and torch.equal(trimmed[3], sentiments)
    with torch.inference_mode():
        fixed = model(ids, mask, aspects, sentiments)
        dynamic = model(*trimmed)
    for key in ["aspect_logits", "sentiment_logits", "aspect_loss", "sentiment_loss"]:
        assert torch.allclose(fixed[key], dynamic[key], atol=1e-6)


def test_fp16_does_not_silently_fall_back_to_cpu(tiny_training, tmp_path):
    with pytest.raises(ValueError, match="FP16 AMP requires CUDA"):
        engine.train(dict(tiny_training, precision="fp16", output=str(tmp_path / "fp16")))


def test_multiple_gpu_launch_is_explicitly_rejected(tiny_training, tmp_path, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="single-GPU"):
        engine.train(dict(tiny_training, output=str(tmp_path / "ddp")))


def test_drive_checkpoint_pair_interruption_resumes_exact_weights(
    tiny_training, tmp_path, monkeypatch
):
    # Force two best selections in this temporary unit fixture only, to exercise
    # interruption between best publication and last publication deterministically.
    original_development = engine.development
    validations = 0

    def ranked_fixture(*args, **kwargs):
        nonlocal validations
        validations += 1
        value = original_development(*args, **kwargs)
        value["metrics"]["pair_micro_f1"] = validations / 100
        return value

    monkeypatch.setattr(engine, "development", ranked_fixture)
    config = dict(tiny_training, preserve_resume_pair=True)
    full = tmp_path / "full"
    engine.train(dict(config, output=str(full)))
    validations = 0
    interrupted = tmp_path / "interrupted"
    original_save = engine.save_atomic

    def fail_last(value, path):
        if Path(path).name == "last.pt" and value["epoch"] == 2:
            raise OSError("unit interruption during last checkpoint write")
        return original_save(value, path)

    with monkeypatch.context() as context:
        context.setattr(engine, "save_atomic", fail_last)
        with pytest.raises(OSError, match="unit interruption"):
            engine.train(dict(config, output=str(interrupted)))
    assert (interrupted / "previous_best.pt").exists()
    resumed = tmp_path / "resumed"
    engine.train(dict(config, output=str(resumed), resume=str(interrupted / "last.pt")))
    expected = torch.load(full / "last.pt", weights_only=True, map_location="cpu")
    actual = torch.load(resumed / "last.pt", weights_only=True, map_location="cpu")
    assert all(
        torch.equal(value, actual["model_state_dict"][name])
        for name, value in expected["model_state_dict"].items()
    )
    assert not (resumed / "previous_best.pt").exists()


@pytest.mark.parametrize("best_metadata_new", [True, False])
def test_resume_best_recovers_after_interrupted_checkpoint_publication(tmp_path, best_metadata_new):
    import torch

    torch.save(dict(epoch=2), tmp_path / "best.pt")
    (tmp_path / "best.json").write_text(json.dumps(dict(epoch=2 if best_metadata_new else 1)))
    torch.save(dict(epoch=1), tmp_path / "previous_best.pt")
    (tmp_path / "previous_best.json").write_text(json.dumps(dict(epoch=1)))
    checkpoint, metadata, saved = engine.resume_best_files(tmp_path, 1)
    assert checkpoint == tmp_path / "previous_best.pt" and saved["epoch"] == 1
    assert json.loads(metadata.read_text())["epoch"] == 1
