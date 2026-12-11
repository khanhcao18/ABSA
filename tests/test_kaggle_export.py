"""Portable package/notebook checks; never download encoders or run CUDA jobs."""

import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from kaggle.import_results import import_results
from kaggle.kaggle_support import assert_cuda, training_command

REPO = Path(__file__).resolve().parents[1]


def test_notebooks_are_clean_executable_python_and_model_specific():
    for model in ("phobert", "bamibert", "goibert", "cafebert"):
        path = REPO / "kaggle" / f"train_{model}.ipynb"
        notebook = json.loads(path.read_text())
        assert notebook["nbformat"] == 4
        cells = notebook["cells"]
        assert len({cell["id"] for cell in cells}) == len(cells)
        scope = {}
        for i, cell in enumerate(cells):
            if cell["cell_type"] != "code":
                continue
            text = "".join(cell["source"])
            compile(text, f"{path.name}:cell{i}", "exec")
            assert cell["execution_count"] is None and cell["outputs"] == []
            if "MODEL =" in text:
                exec(text, scope)
        assert scope["MODEL"] == model
        assert scope["MICRO_BATCH"] * scope["ACCUMULATION"] == 16
        assert scope["PRECISION"] == "fp16"
        assert str(scope["RUN"]).startswith("/kaggle/working/")
        command = training_command(
            model,
            scope["RUN"],
            micro_batch=scope["MICRO_BATCH"],
            accumulation=scope["ACCUMULATION"],
        )
        assert command[command.index("--device") + 1] == "cuda"
        assert "--gradient-checkpointing" in command


def test_export_is_integrity_checked_and_has_no_large_private_or_ui_files(tmp_path):
    archive = REPO / "exports/absa_kaggle.zip"
    with zipfile.ZipFile(archive) as source:
        assert source.testzip() is None
        manifest = json.loads(source.read("PACKAGE_MANIFEST.json"))
        assert set(source.namelist()) == set(manifest["files"]) | {"PACKAGE_MANIFEST.json"}
        for name, expected in manifest["files"].items():
            path = Path(name)
            assert not path.is_absolute() and ".." not in path.parts
            assert not set(path.parts) & {".git", ".venv", "cache", ".cache", "__pycache__", "runs"}
            assert path.suffix not in {".pt", ".bin", ".safetensors", ".pptx", ".pdf", ".jar"}
            assert path.name not in {"app.py", ".env", "token", "stored_tokens"}
            content = source.read(name)
            assert hashlib.sha256(content).hexdigest() == expected
            if path.suffix in {".py", ".json", ".ipynb", ".md", ".txt"}:
                assert b"/Users/" not in content
                assert (
                    b"hf_" not in content or b"hf_cache" in content or b"hf hub" in content.lower()
                )
        for name in (
            "experiments/splits/derived_seed42/train.csv",
            "experiments/splits/derived_seed42/dev.csv",
            "experiments/exp01_main/clean_test.csv",
            "experiments/exp01_main/sample_ids.json",
        ):
            assert source.read(name) == (REPO / name).read_bytes()
        source.extractall(tmp_path)
    # A fresh process imports only the exported project, not modules from this checkout.
    script = """
import sys
from pathlib import Path
import transformer_absa.engine
from kaggle_support import verify_package
assert Path(transformer_absa.engine.__file__).resolve().is_relative_to(Path.cwd())
assert 'gradio' not in sys.modules and 'inference' not in sys.modules
print(verify_package())
"""
    env = dict(os.environ, PYTHONPATH="", PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1")
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "'train': 6813" in result.stdout and "'clean_test': 2217" in result.stdout
    for command in ("train_transformer.py", "evaluate_transformer.py", "audit_transformer_data.py"):
        result = subprocess.run(
            [sys.executable, command, "--help"],
            cwd=tmp_path,
            env=env,
            text=True,
            capture_output=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr


def test_cuda_notebook_guard_rejects_no_gpu(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        assert_cuda()


def test_result_import_rejects_zip_slip_without_touching_destination(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("../escape", "not a result")
    with pytest.raises(ValueError, match="Unsafe ZIP member"):
        import_results(archive, tmp_path / "destination")
    assert not (tmp_path / "destination").exists()


def test_result_import_never_overwrites_existing_run(tmp_path):
    archive = tmp_path / "existing.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("RESULTS_MANIFEST.json", json.dumps(dict(run_id="existing", files={})))
    destination = tmp_path / "destination"
    keep = destination / "runs/existing/keep.txt"
    keep.parent.mkdir(parents=True)
    keep.write_text("preserve")
    with pytest.raises(ValueError, match="already exists"):
        import_results(archive, destination)
    assert keep.read_text() == "preserve"
