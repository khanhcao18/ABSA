"""Orchestration-only tests; no local model training or GPU job is executed."""

import json
import subprocess
from pathlib import Path

import pytest

from colab import batch_runner as batch

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {name: (1, 16) if name == "cafebert" else (8, 2) for name in batch.ORDER}


def test_unified_notebook_is_selectable_and_uses_original_setup():
    notebook = json.loads((ROOT / "colab/train_all_models.ipynb").read_text())
    text = []
    scope = {}
    for i, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        compile(source, f"all_models:{i}", "exec")
        assert cell["execution_count"] is None and cell["outputs"] == []
        if "MODELS_TO_TRAIN =" in source:
            exec(source, scope)
        text.append(source)
    all_code = "\n".join(text)
    assert scope["MODELS_TO_TRAIN"] == list(batch.ORDER)
    assert all_code.count("drive.mount(") == 1
    assert all_code.count("support.install_missing(") == 1
    assert "run_sequence(" in all_code
    assert scope["PACKAGE"].name == "absa_colab.zip"
    for name in batch.ORDER:
        assert (ROOT / "colab" / f"train_{name}.ipynb").is_file()


def test_sequential_failure_retains_prior_results_and_continues(tmp_path, monkeypatch):
    events = []
    monkeypatch.setattr(batch, "release_gpu", lambda: events.append("release"))

    def one(root, model, **kwargs):
        events.append(model)
        if model == "phobert":
            raise RuntimeError("unit simulated failure; no training")
        return dict(model=model, pair_micro_f1=0.5, unit_fixture=True)

    monkeypatch.setattr(batch, "run_one", one)
    with pytest.warns(UserWarning, match="phobert: failed"):
        folder, rows, records = batch.run_sequence(
            tmp_path, ["cafebert", "bamibert", "phobert", "goibert"], profiles=PROFILES
        )
    assert [e for e in events if e != "release"] == list(batch.ORDER)
    assert events.count("release") == 8
    assert [r["status"] for r in records] == ["complete", "failed", "complete", "complete"]
    assert len(rows) == 3 and len(json.loads((folder / "benchmark.json").read_text())) == 3
    assert (folder / "benchmark.csv").is_file()
    assert json.loads((folder / "model_status.json").read_text())[1]["error"].startswith(
        "RuntimeError"
    )


def test_completed_model_skips_download_smoke_and_training(tmp_path, monkeypatch):
    run = tmp_path / "completed"
    monkeypatch.setattr(
        batch.support, "select_run", lambda *a, **k: dict(run=run, resume=None, reused=True)
    )
    monkeypatch.setattr(batch, "completed_evaluation", lambda *a: tmp_path / "metrics")
    expected = dict(model="goibert", pair_micro_f1=0.5, unit_fixture=True)
    monkeypatch.setattr(batch, "measured_row", lambda *a: expected)

    def forbidden(*args, **kwargs):
        raise AssertionError("Completed models must not download or retrain")

    monkeypatch.setattr(batch.support.shared, "download_pretrained", forbidden)
    monkeypatch.setattr(batch.support.shared, "run_logged", forbidden)
    assert (
        batch.run_one(
            tmp_path,
            "goibert",
            micro_batch=8,
            accumulation=2,
            num_workers=2,
            resume="auto",
            fresh=False,
            cafebert_min_gib=12,
            evaluate_final=True,
            record={},
        )
        == expected
    )


def test_cafebert_low_vram_skips_before_any_download_or_training(tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (6 * 1024**3, 8 * 1024**3))
    monkeypatch.setattr(
        batch.support,
        "select_run",
        lambda *a, **k: dict(run=tmp_path / "new", resume=None, reused=False),
    )

    def forbidden(*a, **k):
        raise AssertionError("Low-memory CafeBERT must be skipped")

    monkeypatch.setattr(batch.support.shared, "download_pretrained", forbidden)
    record = {}
    with pytest.warns(UserWarning, match="CafeBERT skipped"):
        row = batch.run_one(
            tmp_path,
            "cafebert",
            micro_batch=1,
            accumulation=16,
            num_workers=2,
            resume="auto",
            fresh=False,
            cafebert_min_gib=12,
            evaluate_final=True,
            record=record,
        )
    assert row is None and record["status"] == "skipped_insufficient_gpu_memory"


def test_observed_cafebert_cuda_oom_is_saved_as_skip(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "release_gpu", lambda: None)

    def one(root, model, **kwargs):
        log = tmp_path / "logs"
        log.mkdir()
        (log / "smoke_train.log").write_text(
            "unit fixture: torch.OutOfMemoryError: CUDA out of memory"
        )
        kwargs["record"].update(logs=str(log), stage="cuda_smoke")
        raise subprocess.CalledProcessError(1, ["unit-only"])

    monkeypatch.setattr(batch, "run_one", one)
    with pytest.warns(UserWarning, match="skipped_insufficient_gpu_memory"):
        folder, rows, records = batch.run_sequence(tmp_path, ["cafebert"], profiles=PROFILES)
    assert not rows and records[0]["status"] == "skipped_insufficient_gpu_memory"
    assert not (folder / "benchmark.csv").exists()
    assert json.loads((folder / "benchmark.json").read_text()) == []


def test_user_interrupt_stops_batch_and_preserves_progress(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "release_gpu", lambda: None)

    def one(*a, **k):
        raise KeyboardInterrupt()

    monkeypatch.setattr(batch, "run_one", one)
    with pytest.raises(KeyboardInterrupt):
        batch.run_sequence(tmp_path, ["goibert", "phobert"], profiles=PROFILES)
    status = json.loads(next((tmp_path / "combined").glob("*/model_status.json")).read_text())
    assert len(status) == 1 and status[0]["status"] == "interrupted"


def test_invalid_selection_rejected_before_gpu_or_training(tmp_path):
    with pytest.raises(ValueError):
        batch.run_sequence(tmp_path, ["unknown"], profiles=PROFILES)
    with pytest.raises(ValueError):
        batch.run_sequence(tmp_path, ["goibert", "goibert"], profiles=PROFILES)
    with pytest.raises(ValueError):
        batch.run_sequence(tmp_path, ["goibert"], profiles={"goibert": (2, 2)})


def test_benchmark_recomputes_metrics_and_rejects_changed_population(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd

    from absa.core.evaluation import targets
    from experiment01.metrics import measure
    from transformer_absa.common import MODELS

    # Synthetic temporary unit fixture; never published as experimental results.
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "experiments/exp01_main"
    data.mkdir(parents=True)
    labels = ["{BATTERY#Positive};", "{CAMERA#Neutral};"]
    pd.DataFrame(dict(comment=["unit pin", "unit camera"], label=labels)).to_csv(
        data / "clean_test.csv", index=False
    )
    (data / "sample_ids.json").write_text(
        json.dumps([dict(sample_id=n, retained=True) for n in ["unit:0", "unit:1"]])
    )
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(
        json.dumps(dict(model_name="goibert", revision=MODELS["goibert"]["revision"]))
    )
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    gc, gs = targets(labels)
    result = measure(gc, gs, gc, gs)
    result.pop("per_aspect")
    result.update(
        model="goibert",
        evaluation_version="exp01a-clean-v1",
        samples=2,
        hardware=dict(cuda_device="unit fixture only", device="cuda"),
        precision="float32",
        batch_size=1,
        repeats=3,
        latency_end_to_end=dict(amortized_ms_per_review=1),
    )
    (evaluation / "metrics.json").write_text(json.dumps(result))

    def predictions(ids):
        np.savez(
            evaluation / "predictions.npz",
            sample_ids=ids,
            gold_aspects=gc,
            gold_sentiments=gs,
            predicted_aspects=gc,
            raw_sentiments=gs,
        )

    monkeypatch.setattr(batch.support.shared, "is_complete", lambda p: True)
    predictions(["unit:0", "unit:1"])
    assert batch.measured_row("goibert", run, evaluation)["pair_micro_f1"] == 1
    predictions(["wrong:0", "unit:1"])
    with pytest.raises(ValueError, match="population"):
        batch.measured_row("goibert", run, evaluation)
    predictions(["unit:0", "unit:1"])
    result["pair_micro_f1"] = 0
    (evaluation / "metrics.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="does not reproduce"):
        batch.measured_row("goibert", run, evaluation)
