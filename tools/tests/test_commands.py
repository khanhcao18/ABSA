"""Unified commands and byte-preserving optional-source archival."""

import hashlib
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest

from absa.__main__ import main
from absa.tools import ARCHIVE, restore_optional, source_bytes


def test_help_does_not_import_or_launch_a_model(monkeypatch, capsys):
    monkeypatch.setattr(
        "absa.__main__.runpy.run_module", lambda *a, **k: pytest.fail("Executed a command")
    )
    main([])
    assert "train-transformer" in capsys.readouterr().out


def test_command_forwards_arguments_and_restores_sys_argv(monkeypatch):
    observed = []
    previous = sys.argv
    monkeypatch.setattr(
        "absa.__main__.runpy.run_module",
        lambda name, **kw: observed.append((name, list(sys.argv), kw)),
    )
    main(["train-transformer", "--model-name", "phobert", "--epochs", "5"])
    assert observed == [
        (
            "absa.cli.train_transformer",
            ["python -m absa train-transformer", "--model-name", "phobert", "--epochs", "5"],
            {"run_name": "__main__"},
        )
    ]
    assert sys.argv is previous


def test_unknown_command_never_executes(monkeypatch):
    monkeypatch.setattr(
        "absa.__main__.runpy.run_module", lambda *a, **k: pytest.fail("Executed a command")
    )
    with pytest.raises(SystemExit) as error:
        main(["unknown"])
    assert error.value.code == 2


def test_old_command_is_importable_without_restoring_loose_files():
    spec = importlib.util.find_spec("absa.cli.plot_training")
    assert spec is not None
    assert spec.loader.get_source(spec.name).encode() == source_bytes("absa/cli/plot_training.py")


def test_archive_sources_and_restore_are_exact_and_idempotent(tmp_path):
    with zipfile.ZipFile(ARCHIVE) as archive:
        files = json.loads(archive.read("ARCHIVE_MANIFEST.json"))["files"]
        for relative, digest in files.items():
            assert hashlib.sha256(archive.read(relative)).hexdigest() == digest
            assert source_bytes(relative) == archive.read(relative)
    assert restore_optional(tmp_path) == len(files)
    assert restore_optional(tmp_path) == 0
    for relative, digest in files.items():
        assert hashlib.sha256((tmp_path / relative).read_bytes()).hexdigest() == digest


def test_restore_checks_all_conflicts_before_writing(tmp_path):
    with zipfile.ZipFile(ARCHIVE) as archive:
        files = json.loads(archive.read("ARCHIVE_MANIFEST.json"))["files"]
    conflict = tmp_path / list(files)[-1]
    conflict.parent.mkdir(parents=True)
    conflict.write_text("keep my changes")
    with pytest.raises(ValueError, match="overwrite"):
        restore_optional(tmp_path)
    assert conflict.read_text() == "keep my changes"
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == [conflict]


def test_tampered_archive_source_is_rejected(tmp_path, monkeypatch):
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("x.py", "changed")
        archive.writestr(
            "ARCHIVE_MANIFEST.json",
            json.dumps({"files": {"x.py": hashlib.sha256(b"original").hexdigest()}}),
        )
    monkeypatch.setattr("absa.tools.ROOT", tmp_path / "empty")
    monkeypatch.setattr("absa.tools.ARCHIVE", path)
    with pytest.raises(ValueError, match="changed"):
        source_bytes("x.py")
    with pytest.raises(ValueError, match="changed"):
        restore_optional(tmp_path / "restored")
    assert not (tmp_path / "restored").exists()


def test_source_lookup_refuses_parent_or_absolute_paths():
    for relative in ["../secret", str(Path("/private/tmp/secret"))]:
        with pytest.raises(ValueError, match="repository-relative"):
            source_bytes(relative)


def test_restore_preflights_parent_file_conflicts(tmp_path):
    conflict = tmp_path / "absa"
    conflict.write_text("keep this file")
    with pytest.raises(ValueError, match="non-directory"):
        restore_optional(tmp_path)
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == [conflict]
    assert conflict.read_text() == "keep this file"


def test_optional_restore_contains_local_tools_without_reintroducing_colab(tmp_path):
    restore_optional(tmp_path)
    files = [p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()]
    assert files
    assert all(path.parts[:2] == ("absa", "cli") for path in files)
    assert not (tmp_path / "colab").exists()
    assert not (tmp_path / "exports").exists()
