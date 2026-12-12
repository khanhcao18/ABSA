"""Colab setup/persistence checks using temporary folders, never a cloud GPU job."""

import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from colab import colab_support as support
from transformer_absa.engine import resume_best_files

ROOT = Path(__file__).resolve().parents[1]


def test_colab_notebooks_compile_and_have_expected_profiles():
    for model in ["phobert", "bamibert", "goibert", "cafebert"]:
        notebook = json.loads((ROOT / "colab" / f"train_{model}.ipynb").read_text())
        scope = {}
        all_code = []
        for i, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            compile(source, f"{model}:{i}", "exec")
            assert cell["outputs"] == [] and cell["execution_count"] is None
            if "MODEL =" in source:
                exec(source, scope)
            all_code.append(source)
        assert scope["MODEL"] == model and scope["MICRO_BATCH"] * scope["ACCUMULATION"] == 16
        assert str(scope["REPOSITORY"]) == "/content/ABSA"
        assert str(scope["DRIVE_ROOT"]).startswith("/content/drive/MyDrive/")
        source = "\n".join(all_code)
        for token in [
            "drive.mount",
            "git",
            "verify_package",
            "verify_transformer_smoke.py",
            "evaluate_transformer.py",
            "--final-test",
            "RESUME_FROM",
        ]:
            assert token in source
        assert "gpu_support.py" in source
        command = support.training_command(
            model,
            Path("/tmp/not-executed"),
            micro_batch=scope["MICRO_BATCH"],
            accumulation=scope["ACCUMULATION"],
        )
        assert "--preserve-resume-pair" in command
        assert command[command.index("--epochs") + 1] == "5"
        assert command[command.index("--precision") + 1] == "fp16"


def test_colab_archive_is_complete_portable_and_standalone(tmp_path):
    with zipfile.ZipFile(ROOT / "exports/absa_colab.zip") as z:
        assert z.testzip() is None
        assert not any("kaggle" in name.lower() for name in z.namelist())
        manifest = json.loads(z.read("PACKAGE_MANIFEST.json"))
        assert set(z.namelist()) == set(manifest["files"]) | {"PACKAGE_MANIFEST.json"}
        assert {"requirements-colab.txt", "gpu_support.py", "colab_support.py"} <= manifest[
            "files"
        ].keys()
        for name, digest in manifest["files"].items():
            content = z.read(name)
            assert hashlib.sha256(content).hexdigest() == digest
            assert not set(Path(name).parts) & {"cache", ".git", ".venv", "runs"}
            if Path(name).suffix in {".py", ".json", ".md", ".ipynb", ".txt"}:
                assert b"/Users/" not in content
        for name in [
            "experiments/splits/derived_seed42/train.csv",
            "experiments/splits/derived_seed42/dev.csv",
            "experiments/exp01_main/clean_test.csv",
            "experiments/exp01_main/sample_ids.json",
        ]:
            assert z.read(name) == (ROOT / name).read_bytes()
        z.extractall(tmp_path)
    code = """
import sys
import colab_support as support
print(support.shared.verify_package())
assert 'gradio' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH="", PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1"),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "'clean_test': 2217" in result.stdout

    for command in (
        "train_transformer.py",
        "evaluate_transformer.py",
        "evaluate_zero_shot.py",
        "audit_transformer_data.py",
        "verify_transformer_smoke.py",
        "setup_transformers.py",
        "import_results.py",
    ):
        result = subprocess.run(
            [sys.executable, command, "--help"],
            cwd=tmp_path,
            env=dict(os.environ, PYTHONPATH="", PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1"),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr


def test_package_setup_is_idempotent_and_protects_existing_outputs(tmp_path):
    repository = tmp_path / "repository"
    archive = ROOT / "exports/absa_colab.zip"
    support.prepare_package(archive, repository)
    keep = repository / "experiments/exp01b_sota/runs/keep.txt"
    keep.parent.mkdir(parents=True)
    keep.write_text("preserved")
    support.prepare_package(archive, repository)
    assert keep.read_text() == "preserved"
    protected = tmp_path / "protected"
    (protected / "experiments/exp01b_sota/runs").mkdir(parents=True)
    with pytest.raises(ValueError, match="overlay refused"):
        support.prepare_package(archive, protected)


def test_protocol_binding_keeps_drive_audits_and_refuses_rebinding(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    drive = tmp_path / "drive"
    first = support.bind_protocols(drive)
    (first / "keep.json").write_text("{}")
    assert support.bind_protocols(drive) == first
    assert Path("experiments/exp01b_sota/protocols/keep.json").is_file()
    with pytest.raises(ValueError, match="another Drive"):
        support.bind_protocols(tmp_path / "another_drive")


def test_auto_resume_creates_new_attempt_and_reuses_complete(tmp_path):
    from transformer_absa.common import MODELS

    folder = tmp_path / "runs/bamibert_colab_seed42_20261211T010000Z"
    folder.mkdir(parents=True)
    config = dict(
        model_name="bamibert",
        pretrained_model=MODELS["bamibert"]["identifier"],
        revision=MODELS["bamibert"]["revision"],
        epochs=5,
        learning_rate=2e-5,
        batch_size=8,
        gradient_accumulation_steps=2,
        seed=42,
        max_length=128,
        gradient_checkpointing=True,
        dynamic_padding=True,
        num_workers=2,
        smoke=False,
        patience=2,
        precision="cuda_fp16_amp",
    )
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "last.pt").write_bytes(b"unit fixture; not a trained checkpoint")
    selection = support.select_run(tmp_path, "bamibert", micro_batch=8, accumulation=2)
    assert selection["resume"] == folder / "last.pt"
    assert selection["run"] != folder and not selection["run"].exists()
    (folder / "best.pt").write_bytes(b"unit fixture only")
    (folder / "history.json").write_text(json.dumps([dict(epoch=1)]))
    (folder / "status.json").write_text(json.dumps(dict(status="complete", completed_epochs=1)))
    selection = support.select_run(tmp_path, "bamibert", micro_batch=8, accumulation=2)
    assert selection["reused"] and selection["run"] == folder


@pytest.mark.parametrize("best_metadata_new", [True, False])
def test_resume_best_recovers_after_interrupted_checkpoint_publication(tmp_path, best_metadata_new):
    import torch

    torch.save(dict(epoch=2), tmp_path / "best.pt")
    (tmp_path / "best.json").write_text(json.dumps(dict(epoch=2 if best_metadata_new else 1)))
    torch.save(dict(epoch=1), tmp_path / "previous_best.pt")
    (tmp_path / "previous_best.json").write_text(json.dumps(dict(epoch=1)))
    checkpoint, metadata, saved = resume_best_files(tmp_path, 1)
    assert checkpoint == tmp_path / "previous_best.pt" and saved["epoch"] == 1
    assert json.loads(metadata.read_text())["epoch"] == 1
