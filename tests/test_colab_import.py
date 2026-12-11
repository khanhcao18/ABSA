"""Colab result import and GPU guards; no cloud job is started."""

import json
import zipfile

import pytest

from colab.gpu_support import assert_cuda
from colab.import_results import import_results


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
