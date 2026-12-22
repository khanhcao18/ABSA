"""Portable, per-person BERT launch commands and versioned data preflight."""

import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest
import torch

from absa.cli import audit_transformer_training, train_transformer
from absa.transformer_absa.data import validate_data_manifest
from training.data import sha256


def load_launcher():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    spec = importlib.util.spec_from_file_location("train_bert", scripts / "train_bert.py")
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, "path", [str(scripts), *sys.path]):
        spec.loader.exec_module(module)
    return module


launcher = load_launcher()


@pytest.fixture
def manifest_inputs(tmp_path):
    paths = {}
    for split, text in [("train", "pin tốt"), ("dev", "camera kém")]:
        path = tmp_path / f"{split}.csv"
        pd.DataFrame({"comment": [text], "label": ["{BATTERY#Positive};"]}).to_csv(
            path, index=False
        )
        paths[split] = path
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            dict(
                dataset_id="test-augmented-v1",
                rows=dict(train=1, dev=1),
                files={p.name: sha256(p) for p in paths.values()},
            )
        )
    )
    return paths, manifest


@pytest.mark.parametrize("model", ["phobert", "bamibert"])
def test_only_assigned_model_is_planned_and_reaches_real_cli(model, tmp_path, monkeypatch):
    args = launcher.parser_for_training().parse_args(["--model", model])
    output = tmp_path / model
    commands = launcher.commands_for(args, output, tmp_path / "audit.json")
    assert len(commands) == (3 if model == "phobert" else 2)
    assert any("absa.cli.setup_transformers" in c for c in commands) == (model == "phobert")
    audit, train = commands[-2:]
    assert audit[audit.index("--models") + 1] == model
    assert train[train.index("--model-name") + 1] == model
    assert "--gradient-checkpointing" in train and "--preserve-resume-pair" in train
    assert "--smoke" not in train and "--final-test" not in train
    monkeypatch.setattr(sys, "argv", ["train_transformer", *train[5:]])
    with patch.object(train_transformer, "train") as run:
        train_transformer.main()
    config = run.call_args.args[0]
    assert config["model_name"] == model
    assert config["learning_rate"] == 3e-4
    assert config["patience"] == 5
    assert config["epochs"] == 20
    assert config["batch_size"] * config["gradient_accumulation_steps"] == 16
    assert config["max_length"] == 128
    assert config["device"] == "auto"
    assert config["precision"] == "fp32"
    assert config["train"].endswith("augmented_v1/train.csv")
    assert config["dev"].endswith("augmented_v1/dev.csv")
    assert config["data_manifest"].endswith("augmented_v1/manifest.json")


@pytest.mark.parametrize("model", ["phobert", "bamibert"])
def test_dry_run_creates_no_files_and_launches_nothing(model, tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "verify", lambda path: {})
    monkeypatch.setattr(
        launcher,
        "validate_data_manifest",
        lambda *args: dict(
            dataset_id="test", split_hashes=dict(train=dict(rows=16813), dev=dict(rows=973))
        ),
    )
    monkeypatch.setattr(sys, "argv", ["train_bert", "--model", model, "--dry-run"])
    with patch.object(launcher, "run_logged") as run:
        launcher.main()
    run.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_completed_output_is_preserved_before_setup(tmp_path):
    args = launcher.parser_for_training().parse_args(
        ["--model", "bamibert", "--output-root", str(tmp_path)]
    )
    output = tmp_path / "bamibert_augmented_v1_lr3e4_es5_seed42"
    output.mkdir()
    keep = output / "best.pt"
    keep.write_bytes(b"existing model")
    with pytest.raises(FileExistsError, match="new --run-tag"):
        launcher.output_for(args)
    assert keep.read_bytes() == b"existing model"


@pytest.mark.parametrize(
    "option,value",
    [
        ("--patience", "-1"),
        ("--learning-rate", "nan"),
        ("--learning-rate", "inf"),
        ("--learning-rate", "0"),
        ("--epochs", "0"),
        ("--batch-size", "0"),
        ("--run-tag", "../escape"),
    ],
)
def test_invalid_settings_fail_before_preflight(option, value, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_bert", "--model", "bamibert", option, value])
    with patch.object(launcher, "verify") as verify:
        with pytest.raises(SystemExit) as error:
            launcher.main()
    assert error.value.code == 2
    verify.assert_not_called()


def test_changed_code_stops_launcher_before_any_subprocess(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_bert", "--model", "bamibert"])
    with patch.object(launcher, "verify", side_effect=ValueError("Changed: trainer")):
        with patch.object(launcher, "run_logged") as run:
            with pytest.raises(SystemExit) as error:
                launcher.main()
    assert error.value.code == 1
    run.assert_not_called()


def test_subprocess_failure_is_logged_and_propagated():
    stream = io.StringIO()
    command = [sys.executable, "-c", "import sys\nprint('fixture output')\nsys.exit(7)"]
    with pytest.raises(subprocess.CalledProcessError) as error:
        launcher.run_logged(command, stream, dict(os.environ))
    assert error.value.returncode == 7
    assert "fixture output" in stream.getvalue()


def test_progress_carriage_returns_survive_real_subprocess_relay(capsys):
    payload = "\rprogress 10%\rprogress 20%\nTiếng Việt 😃\n"
    command = [
        sys.executable,
        "-c",
        f"import os\nos.write(1, bytes.fromhex('{payload.encode('utf-8').hex()}'))",
    ]
    stream = io.StringIO()
    launcher.run_logged(command, stream, dict(os.environ))
    assert capsys.readouterr().out.endswith(payload)
    assert stream.getvalue().endswith(payload)


def test_progress_relay_decodes_utf8_split_between_chunks(capsys):
    payload = "\rđang train 😃\rđã xong\n"
    stream = io.StringIO()
    with patch.object(launcher.subprocess, "Popen") as popen:
        process = popen.return_value.__enter__.return_value
        process.stdout.read1.side_effect = [bytes([b]) for b in payload.encode("utf-8")] + [b""]
        process.wait.return_value = 0
        launcher.run_logged(["fixture"], stream, {})
    assert capsys.readouterr().out.endswith(payload)
    assert stream.getvalue().endswith(payload)


def test_manifest_rejects_changed_bytes_and_wrong_row_counts(manifest_inputs):
    paths, manifest_path = manifest_inputs
    identity = validate_data_manifest(paths["train"], paths["dev"], manifest_path)
    assert identity["dataset_id"] == "test-augmented-v1"
    assert identity["split_hashes"]["train"]["rows"] == 1
    original = paths["train"].read_bytes()
    paths["train"].write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="does not match"):
        validate_data_manifest(paths["train"], paths["dev"], manifest_path)
    paths["train"].write_bytes(original)
    manifest = json.loads(manifest_path.read_text())
    manifest["rows"]["train"] = 2
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="row count"):
        validate_data_manifest(paths["train"], paths["dev"], manifest_path)


@pytest.mark.parametrize("token_collision", [False, True])
def test_input_audit_checks_full_dataset_and_blocks_token_collisions(
    manifest_inputs, monkeypatch, tmp_path, token_collision
):
    paths, manifest = manifest_inputs
    args = SimpleNamespace(
        train=paths["train"],
        dev=paths["dev"],
        data_manifest=manifest,
        models=["bamibert"],
        max_length=128,
        hf_cache=None,
        offline=True,
        text_cache=tmp_path / "text.sqlite",
        vncorenlp_dir=None,
        output=tmp_path / "inputs.json",
    )

    def tokenizer(texts, **kwargs):
        return {
            "input_ids": torch.tensor(
                [[1, 2 if token_collision or "pin" in text else 3, 4] for text in texts]
            )
        }

    monkeypatch.setattr(
        audit_transformer_training.AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer
    )
    if token_collision:
        with pytest.raises(ValueError, match="overlap Train"):
            audit_transformer_training.run(args)
        assert json.loads(args.output.read_text())["models"]["bamibert"][
            "train_dev_overlap_positions"
        ] == [0]
    else:
        result = audit_transformer_training.run(args)
        assert result["status"] == "verified_training_inputs"
        assert result["test_loaded"] is False
        assert result["encoder_weights_loaded"] is False


def test_windows_memory_accounting_without_resource(monkeypatch):
    from transformer_absa import runtime

    monkeypatch.setattr(runtime, "resource", None)
    monkeypatch.setattr(
        runtime.psutil,
        "Process",
        lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=100, peak_wset=200)),
    )
    result = runtime.memory(torch.device("cpu"))
    assert result["process_rss_bytes"] == 100
    assert result["os_process_peak_rss_bytes"] == 200
