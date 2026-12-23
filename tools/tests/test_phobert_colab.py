"""Self-contained notebook, persistent run planning and the real trainer argument contract."""

import base64
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load_file(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = load_file("build_phobert_colab", "tools/scripts/build_phobert_colab.py")
runtime = load_file("phobert_colab_runtime", "tools/notebooks/phobert_colab_runtime.py")


@pytest.fixture
def recipe():
    return dict(
        model_name="phobert",
        learning_rate=2e-5,
        epochs=20,
        patience=5,
        batch_size=8,
        gradient_accumulation_steps=2,
        max_length=128,
        precision="fp32",
    )


def notebook_bundle():
    notebook = json.loads((ROOT / "tools/notebooks/PhoBERT_Colab.ipynb").read_text())
    source = next(cell["source"] for cell in notebook["cells"] if "BUNDLE_B64 =" in cell["source"])
    import ast

    assignments = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in {"BUNDLE_B64", "BUNDLE_SHA256"}:
                assignments[node.targets[0].id] = ast.literal_eval(node.value)
    payload = base64.b64decode(assignments["BUNDLE_B64"])
    assert hashlib.sha256(payload).hexdigest() == assignments["BUNDLE_SHA256"]
    return notebook, payload


def test_notebook_is_unexecuted_and_embedded_sources_match_current_files(tmp_path):
    notebook, payload = notebook_bundle()
    assert payload == builder.build_bundle()
    assert notebook["nbformat"] == 4 and notebook["nbformat_minor"] == 5
    assert notebook["metadata"]["accelerator"] == "GPU"
    ids = [c["id"] for c in notebook["cells"]]
    assert len(ids) == len(set(ids))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []
            compile(cell["source"], cell["id"], "exec")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        manifest = json.loads(archive.read("bundle_manifest.json"))
        assert manifest["train_samples"] == 16813 and manifest["dev_samples"] == 973
        assert manifest["test_data_included"] is False
        assert manifest["pretrained_weights_included"] is False
        for name, expected in manifest["files"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == expected
            assert Path(name).suffix not in {".pt", ".pth", ".safetensors"}
            assert not name.endswith("Test.csv") and not name.endswith("clean_test.csv")
            assert ".env" not in Path(name).parts and ".git" not in Path(name).parts
            path = ROOT / name
            if path.is_file():
                assert archive.read(name) == path.read_bytes(), f"Rebuild notebook: {name} changed"
            target = tmp_path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))
        runtime.verify_bundle(tmp_path, manifest)
        changed = tmp_path / "absa/cli/train_transformer.py"
        changed.write_text("changed source")
        with pytest.raises(ValueError, match="Bundle file changed"):
            runtime.verify_bundle(tmp_path, manifest)


def test_embedded_extraction_cell_and_isolated_trainer_import(tmp_path):
    notebook, _ = notebook_bundle()
    source = next(c["source"] for c in notebook["cells"] if "BUNDLE_B64 =" in c["source"])
    source = source.replace("Path('/content')", f"Path({str(tmp_path)!r})")
    source = "from pathlib import Path\n" + source
    source += "\nimport subprocess\n"
    source += "subprocess.run([sys.executable, '-m', 'absa.cli.train_transformer', '--help'], cwd=PROJECT, check=True)\n"
    source += "subprocess.run([sys.executable, '-m', 'absa.cli.setup_transformers', '--help'], cwd=PROJECT, check=True)\n"
    script = tmp_path / "extract_and_import.py"
    script.write_text(source, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert "--data-manifest" in result.stdout
    assert "--segmenter" in result.stdout


def test_notebook_defaults_gpu_guard_smoke_and_drive_output():
    notebook, _ = notebook_bundle()
    config = next(c["source"] for c in notebook["cells"] if "RECIPE = dict(" in c["source"])
    scope = {}
    exec(config, scope)
    assert scope["RECIPE"]["learning_rate"] == 2e-5
    assert scope["RECIPE"]["epochs"] == 20
    assert scope["RECIPE"]["patience"] == 5
    assert scope["PRECISION"] == "fp32" and scope["RUN_SMOKE_TEST"] is True
    text = "\n".join(c["source"] for c in notebook["cells"] if "BUNDLE_B64 =" not in c["source"])
    assert "torch.cuda.is_available()" in text
    assert "choose_attempt(" in text and "Google Drive" in text
    assert "verify_transformer_smoke" in text
    assert "getpass(" in text and "userdata.get('HF_TOKEN')" in text
    assert "--final-test" not in text


@pytest.mark.parametrize("smoke", [False, True])
def test_notebook_command_reaches_existing_training_cli(recipe, tmp_path, monkeypatch, smoke):
    from absa.cli import train_transformer

    paths = {k: tmp_path / k for k in ("vncorenlp", "hf_cache", "text_cache")}
    command = runtime.training_command(ROOT, tmp_path / "run", recipe, paths, smoke=smoke)
    monkeypatch.setattr(sys, "argv", ["train_transformer", *command[5:]])
    with patch.object(train_transformer, "train") as train:
        train_transformer.main()
    config = train.call_args.args[0]
    assert config["epochs"] == (1 if smoke else 20)
    assert config["learning_rate"] == 2e-5 and config["patience"] == 5
    assert config["device"] == "cuda" and config["precision"] == "fp32"
    assert config["preserve_resume_pair"] is True
    assert config["data_manifest"].endswith("augmented_v1/manifest.json")
    assert config["smoke"] is smoke
    if smoke:
        assert config["train_limit"] == 32 and config["dev_limit"] == 8


def test_attempts_resume_completed_epochs_without_overwriting(recipe, tmp_path):
    job = tmp_path / "job"
    first = runtime.choose_attempt(job, recipe, "bundle", {"revision": "pinned"})
    assert first["action"] == "new" and first["resume"] is None
    run = Path(first["output"])
    assert not run.exists()  # The core trainer requires a new/empty output.
    run.mkdir()
    (run / "last.pt").write_bytes(b"checkpoint fixture")
    (run / "best.pt").write_bytes(b"best fixture")
    (run / "status.json").write_text('{"status":')  # Interrupted JSON publication.
    second = runtime.choose_attempt(job, recipe, "bundle", {"revision": "pinned"})
    assert second["action"] == "resume"
    assert second["resume"] == str(run / "last.pt")
    assert second["output"] != first["output"]
    assert (run / "last.pt").read_bytes() == b"checkpoint fixture"


def test_no_checkpoint_preserves_old_attempt_and_starts_new(recipe, tmp_path):
    first = runtime.choose_attempt(tmp_path, recipe, "bundle", {})
    output = Path(first["output"])
    output.mkdir()
    (output / "status.json").write_text(json.dumps(dict(status="interrupted")))
    second = runtime.choose_attempt(tmp_path, recipe, "bundle", {})
    assert second["action"] == "new" and second["resume"] is None
    assert second["output"] != first["output"]
    assert (output / "status.json").is_file()


def test_resume_interrupted_before_new_checkpoint_keeps_original_source(recipe, tmp_path):
    first = runtime.choose_attempt(tmp_path, recipe, "bundle", {})
    output = Path(first["output"])
    output.mkdir()
    (output / "last.pt").write_bytes(b"completed epoch")
    (output / "best.pt").write_bytes(b"selected epoch")
    second = runtime.choose_attempt(tmp_path, recipe, "bundle", {})
    assert second["resume"] == str(output / "last.pt")
    interrupted = Path(second["output"])
    interrupted.mkdir()
    (interrupted / "status.json").write_text(json.dumps(dict(status="interrupted")))
    third = runtime.choose_attempt(tmp_path, recipe, "bundle", {})
    assert third["action"] == "resume"
    assert third["resume"] == str(output / "last.pt")
    assert third["output"] != second["output"]


def test_completed_run_is_not_retrained(recipe, tmp_path):
    first = runtime.choose_attempt(tmp_path, recipe, "bundle", {})
    output = Path(first["output"])
    output.mkdir()
    for name in ["best.pt", "last.pt", "config.json"]:
        (output / name).write_text("fixture")
    (output / "status.json").write_text(json.dumps(dict(status="complete")))
    plan = runtime.choose_attempt(tmp_path, recipe, "bundle", {})
    assert plan["action"] == "complete" and plan["output"] == str(output)


@pytest.mark.parametrize("change", ["recipe", "bundle", "preprocessing"])
def test_resume_refuses_changed_training_condition(recipe, tmp_path, change):
    runtime.choose_attempt(tmp_path, recipe, "bundle", {"signature": "one"})
    updated_recipe = dict(recipe, precision="fp16") if change == "recipe" else recipe
    bundle = "new-bundle" if change == "bundle" else "bundle"
    signature = {"signature": "two" if change == "preprocessing" else "one"}
    with pytest.raises(ValueError, match="Choose a new RUN_NAME"):
        runtime.choose_attempt(tmp_path, updated_recipe, bundle, signature)


def test_explicit_resume_must_have_matching_request(recipe, tmp_path):
    first = runtime.choose_attempt(tmp_path / "one", recipe, "bundle", {})
    output = Path(first["output"])
    output.mkdir()
    with pytest.raises(ValueError, match="No last.pt"):
        runtime.choose_attempt(tmp_path / "two", recipe, "bundle", {}, resume_from=str(output))


def test_streaming_uses_one_panel_preserves_raw_log_and_propagates_error(tmp_path, monkeypatch):
    updates = []
    display_module = SimpleNamespace(
        HTML=lambda text: text,
        display=lambda *a, **k: SimpleNamespace(update=updates.append),
    )
    monkeypatch.setitem(sys.modules, "IPython.display", display_module)
    payload = "start\n\r10%\r20%\nTiếng Việt 😃\n"
    command = [
        sys.executable,
        "-c",
        f"import os\nos.write(1, bytes.fromhex('{payload.encode().hex()}'))",
    ]
    log = tmp_path / "console.log"
    runtime.execute(command, tmp_path, log, dict(os.environ))
    assert log.read_bytes() == payload.encode()
    assert "20%" in updates[-1] and "10%" not in updates[-1]
    assert "Tiếng Việt 😃" in updates[-1]
    with pytest.raises(subprocess.CalledProcessError):
        runtime.execute([sys.executable, "-c", "raise SystemExit(7)"], tmp_path, log)
