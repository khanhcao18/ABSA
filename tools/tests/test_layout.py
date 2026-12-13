"""Five-folder layout, relocated resources and strict historical integrity checks."""

from pathlib import Path

from absa.paths import ROOT, historical_source_matches, resolve_path
from experiments.exp02_aspect_complexity.evaluation import read_json


def test_exactly_five_visible_top_level_directories():
    names = {p.name for p in ROOT.iterdir() if p.is_dir() and not p.name.startswith(".")}
    assert names == {"absa", "data", "experiments", "docs", "tools"}


def test_old_and_new_resource_paths_resolve_to_same_existing_files():
    for old, new in [
        ("datasets/UIT-ViSFD/Test.csv", "data/datasets/UIT-ViSFD/Test.csv"),
        ("artifacts/neural/CAE_checkpoint50.pth", "data/artifacts/neural/CAE_checkpoint50.pth"),
        (
            "evaluations/legacy_check_01/results.json",
            "experiments/evaluations/legacy_check_01/results.json",
        ),
        ("training/models.py", "absa/training/models.py"),
        ("transformer_absa/model.py", "absa/transformer_absa/model.py"),
        ("experiment01/metrics.py", "absa/experiment01/metrics.py"),
    ]:
        assert resolve_path(old) == ROOT / new
        assert resolve_path(ROOT / old) == ROOT / new
        assert resolve_path(new).is_file()


def test_external_absolute_paths_are_not_redirected(tmp_path):
    path = tmp_path / "artifacts/keep.txt"
    path.parent.mkdir()
    path.write_text("external fixture")
    assert resolve_path(path) == path
    assert resolve_path(path.with_name("missing.txt")) == path.with_name("missing.txt")


def test_former_checkout_name_in_saved_metadata_is_supported():
    old = Path("/synthetic/github/deploy-with-gradio/datasets/UIT-ViSFD/Train.csv")
    assert resolve_path(old) == ROOT / "data/datasets/UIT-ViSFD/Train.csv"


def test_historical_snapshot_is_only_for_original_python_sources(tmp_path):
    manifest = read_json(ROOT / "experiments/exp02_aspect_complexity/models.json")
    source = "training/data.py"
    expected = manifest["frozen_files"][source]
    assert historical_source_matches(source, expected, ROOT)
    assert not historical_source_matches(source, "0" * 64, ROOT)
    assert not historical_source_matches(source, expected, tmp_path)
    assert not historical_source_matches("data/artifacts/best.pt", expected, ROOT)
    assert not historical_source_matches("datasets/UIT-ViSFD/Test.csv", expected, ROOT)
