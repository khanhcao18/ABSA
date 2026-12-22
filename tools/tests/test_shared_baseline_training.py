"""Shared inputs, offline tokenizer selection and safe group training preflight."""

import argparse
import importlib
import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from absa.core import inference


def load_script(name):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    spec = importlib.util.spec_from_file_location(name, scripts / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    # Standalone scripts import sibling helpers; avoid the historical `tools`
    # module alias supplied by absa/tools.py on the training import path.
    with patch.object(sys, "path", [str(scripts), *sys.path]):
        spec.loader.exec_module(module)
    return module


launcher = load_script("train_baseline_group")
prepare = load_script("prepare_baseline_data").prepare


def write_frame(path, comments, labels):
    pd.DataFrame(
        {"index": list(map(str, range(len(comments)))), "comment": comments, "label": labels}
    ).to_csv(path, index=False)


def source_files(tmp_path):
    old, synthetic, dev, test = [
        tmp_path / f"{name}.csv" for name in ["old", "synthetic", "dev", "test"]
    ]
    write_frame(
        old,
        ["Camera chụp rất đẹp", "Pin dùng được hai ngày"],
        ["{CAMERA#Positive};", "{BATTERY#Positive};"],
    )
    write_frame(
        synthetic,
        ["Bộ nhớ trong là 128 GB", "Giá quá cao"],
        ["{STORAGE#Neutral};", "{PRICE#Negative};"],
    )
    write_frame(dev, ["Màn hình bị ám vàng"], ["{SCREEN#Negative};"])
    write_frame(test, ["Nhân viên hỗ trợ tận tình"], ["{SER&ACC#Positive};"])
    return old, synthetic, dev, test


def test_merge_preserves_all_source_labels_provenance_and_dev_bytes_and_is_repeatable(tmp_path):
    old, synthetic, dev, test = source_files(tmp_path)
    originals = {p: p.read_bytes() for p in [old, synthetic, dev, test]}
    output = tmp_path / "augmented_v1"
    manifest = prepare(old, synthetic, dev, output, test)
    merged = pd.read_csv(output / "train.csv", dtype=str)
    assert manifest["rows"] == dict(old_train=2, synthetic=2, train=4, dev=1)
    assert merged["index"].tolist() == ["0", "1", "2", "3"]
    assert merged.source.tolist() == ["UIT-ViSFD:Train"] * 2 + ["Synthetic_10k"] * 2
    assert merged.source_index.tolist() == ["0", "1", "0", "1"]
    assert merged.label.tolist() == [
        "{CAMERA#Positive};",
        "{BATTERY#Positive};",
        "{STORAGE#Neutral};",
        "{PRICE#Negative};",
    ]
    assert (output / "dev.csv").read_bytes() == originals[dev]
    assert all(p.read_bytes() == payload for p, payload in originals.items())
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    assert prepare(old, synthetic, dev, output, test) == manifest
    assert all((output / name).read_bytes() == payload for name, payload in before.items())


def test_merge_rejects_preprocessed_overlap_before_writing_outputs(tmp_path):
    old, synthetic, dev, test = source_files(tmp_path)
    write_frame(dev, ["CAMERA chụp rất đẹp!"], ["{CAMERA#Positive};"])
    output = tmp_path / "augmented_v1"
    with pytest.raises(ValueError, match="overlapping"):
        prepare(old, synthetic, dev, output, test)
    assert not output.exists()


def test_merge_never_overwrites_an_existing_different_dataset(tmp_path):
    old, synthetic, dev, test = source_files(tmp_path)
    output = tmp_path / "augmented_v1"
    output.mkdir()
    (output / "train.csv").write_text("keep this existing dataset")
    with pytest.raises(FileExistsError, match="new version"):
        prepare(old, synthetic, dev, output, test)
    assert (output / "train.csv").read_text() == "keep this existing dataset"
    assert not (output / "dev.csv").exists()


def test_default_tokenizer_uses_git_bundled_assets_offline_before_legacy_cache(
    monkeypatch, tmp_path
):
    bundled = tmp_path / "data/tokenizers/bkai-vietnamese-bi-encoder"
    cached = tmp_path / ".cache/tokenizer"
    for path in [bundled, cached]:
        path.mkdir(parents=True)
        (path / "tokenizer_config.json").write_text("{}")
    monkeypatch.setattr(inference, "ROOT", tmp_path)
    monkeypatch.delenv("ABSA_TOKENIZER_PATH", raising=False)
    inference.get_tokenizer.cache_clear()
    try:
        with patch("transformers.AutoTokenizer.from_pretrained") as load:
            inference.get_tokenizer()
        load.assert_called_once_with(
            str(bundled), use_fast=False, trust_remote_code=False, local_files_only=True
        )
    finally:
        inference.get_tokenizer.cache_clear()


def launcher_args(tmp_path, group="joint"):
    return argparse.Namespace(
        group=group,
        output_root=tmp_path,
        run_tag="test",
        seed=42,
        jobs=4,
        probability=False,
        epochs=20,
        batch_size=8,
        learning_rate=3e-4,
        weight_decay=0.0,
        patience=5,
        skip_svm=False,
        device="cpu",
        allow_nondeterministic=False,
    )


def test_group_commands_assign_five_baselines_and_use_same_shared_inputs(tmp_path):
    mine = launcher.commands_for(launcher_args(tmp_path, "mine"))
    joint = launcher.commands_for(launcher_args(tmp_path, "joint"))
    assert [name for name, command in mine] == ["SVM", "LSTM Raw", "LSTM + Attention"]
    assert [name for name, command in joint] == ["Joint Model Share", "Joint Model w/o Share"]
    for name, command in mine + joint:
        assert (
            Path(command[command.index("--train") + 1])
            .as_posix()
            .endswith("experiments/splits/augmented_v1/train.csv")
        )
        assert (
            Path(command[command.index("--dev") + 1])
            .as_posix()
            .endswith("experiments/splits/augmented_v1/dev.csv")
        )
        assert "--test" not in command
        if name != "SVM":
            assert command[command.index("--model") + 1] == name
            assert "--random-embeddings" in command
            assert float(command[command.index("--weight-decay") + 1]) == 0.0
            assert float(command[command.index("--learning-rate") + 1]) == 3e-4
            assert int(command[command.index("--patience") + 1]) == 5
        else:
            assert "--weight-decay" not in command
            assert "--patience" not in command


def test_skip_svm_preserves_completed_svm_and_still_trains_both_lstms(tmp_path):
    args = launcher_args(tmp_path, "mine")
    args.skip_svm = True
    (tmp_path / "svm_test_seed42").mkdir()
    (tmp_path / "svm_test_seed42/metadata.json").write_text("keep this completed SVM")
    commands = launcher.commands_for(args)
    assert [name for name, command in commands] == ["LSTM Raw", "LSTM + Attention"]
    assert (tmp_path / "svm_test_seed42/metadata.json").read_text() == "keep this completed SVM"


@pytest.mark.parametrize("model", inference.NEURAL_MODELS)
def test_direct_neural_cli_uses_shared_wd0_recipe(model, monkeypatch, tmp_path):
    from absa.cli import train_neural as cli

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_neural",
            "--model",
            model,
            "--train",
            "unused-train.csv",
            "--dev",
            "unused-dev.csv",
            "--output",
            str(tmp_path),
            "--random-embeddings",
        ],
    )
    with patch.object(cli, "train_neural") as train:
        cli.main()
    config = train.call_args.args[0]
    assert config["weight_decay"] == 0.0
    assert config["batch_size"] == 8
    assert config["learning_rate"] == 3e-4
    assert config["patience"] == 5
    assert config["selection_metric"] == "acd_per_aspect_positive_macro_f1"
    assert config["training_profile"] == "neural-wd0-v1"


def test_group_preflights_all_run_directories_before_any_model_starts(monkeypatch, tmp_path):
    (tmp_path / "joint_without_share_test_seed42").mkdir()
    (tmp_path / "joint_without_share_test_seed42/config.json").write_text("{}")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_baseline_group.py",
            "--group",
            "joint",
            "--run-tag",
            "test",
            "--output-root",
            str(tmp_path),
        ],
    )
    monkeypatch.setattr(launcher, "verify", lambda path: {"padding_semantics": "masked-v2"})
    with patch.object(launcher.subprocess, "run") as run:
        with pytest.raises(SystemExit) as error:
            launcher.main()
    assert error.value.code == 1
    run.assert_not_called()


@pytest.mark.parametrize("value", [-1, 0, 2])
def test_direct_neural_cli_validates_and_forwards_patience(value, monkeypatch, tmp_path):
    from absa.cli import train_neural as cli

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_neural",
            "--model",
            "LSTM Raw",
            "--train",
            "train.csv",
            "--dev",
            "dev.csv",
            "--output",
            str(tmp_path),
            "--random-embeddings",
            "--patience",
            str(value),
        ],
    )
    with patch.object(cli, "train_neural") as train:
        if value < 0:
            with pytest.raises(SystemExit) as error:
                cli.main()
            assert error.value.code == 2
            train.assert_not_called()
        else:
            cli.main()
            assert train.call_args.args[0]["patience"] == value


def test_dry_run_never_launches_training(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_baseline_group.py",
            "--group",
            "joint",
            "--dry-run",
            "--output-root",
            str(tmp_path),
        ],
    )
    monkeypatch.setattr(launcher, "verify", lambda path: {"padding_semantics": "masked-v2"})
    with patch.object(launcher.subprocess, "run") as run:
        launcher.main()
    run.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_group_forces_shared_tokenizer_and_passes_real_cli_args(monkeypatch, tmp_path):
    monkeypatch.setenv("ABSA_TOKENIZER_PATH", "different-personal-tokenizer")
    monkeypatch.setattr(
        sys, "argv", ["train_baseline_group.py", "--group", "joint", "--output-root", str(tmp_path)]
    )
    monkeypatch.setattr(launcher, "verify", lambda path: {"padding_semantics": "masked-v2"})
    with patch.object(launcher.subprocess, "run") as run:
        launcher.main()
    assert run.call_count == 2
    for call in run.call_args_list:
        assert call.kwargs["check"] is True
        assert call.kwargs["env"]["ABSA_TOKENIZER_PATH"] == str(
            launcher.ROOT / "data/tokenizers/bkai-vietnamese-bi-encoder"
        )


def test_prepared_repo_inputs_and_tokenizer_manifest_are_consistent():
    root = launcher.ROOT
    dataset = json.loads((root / "experiments/splits/augmented_v1/manifest.json").read_text())
    assert dataset["rows"] == dict(old_train=6813, synthetic=10000, train=16813, dev=973)
    token = json.loads(
        (root / "data/tokenizers/bkai-vietnamese-bi-encoder/manifest.json").read_text()
    )
    assert token["pad_token_id"] == 1 and token["length"] == 64001
    assert all(
        result == "disjoint"
        for methods in dataset["overlap_checks"].values()
        for result in methods.values()
    )
    loader = load_script("verify_baseline_code")
    manifest = loader.verify(loader.DEFAULT_MANIFEST)
    assert manifest["padding_semantics"] == "masked-v2"
    assert manifest["training_profile"] == "neural-wd0-v1"
    assert manifest["neural_training_defaults"]["weight_decay"] == 0.0
    assert manifest["neural_training_defaults"]["batch_size"] == 8
    assert manifest["neural_training_defaults"]["learning_rate"] == 3e-4
    assert manifest["neural_training_defaults"]["patience"] == 5
