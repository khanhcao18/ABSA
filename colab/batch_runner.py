"""Sequential orchestration around existing subprocess trainers; no training loop here."""

import gc
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

if globals().get("__package__"):
    from . import colab_support as support
else:
    import colab_support as support

ORDER = ("goibert", "phobert", "bamibert", "cafebert")


def timestamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def release_gpu():
    # Every model/checkpoint lives in a subprocess; its CUDA context dies on exit.
    import torch

    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        except RuntimeError as error:
            warnings.warn(f"CUDA cleanup failed: {error}; persisted results remain on Drive")


def cafebert_memory_warning(minimum_gib):
    import torch

    free, total = torch.cuda.mem_get_info(0)
    available = free / 1024**3
    if available < minimum_gib:
        return f"CafeBERT skipped: only {available:.1f} GiB free GPU memory ({total / 1024**3:.1f} GiB total); conservative full-AdamW guard requires {minimum_gib:.1f} GiB. No LoRA/frozen-encoder fallback."
    return None


def completed_evaluation(root, run):
    base = Path(root) / "metrics" / run.name
    candidates = [base, *sorted(base.parent.glob(run.name + "_retry_*"), reverse=True)]
    for path in candidates:
        state = path / "status.json"
        try:
            complete = json.loads(state.read_text()).get("status") == "complete"
        except (OSError, ValueError):
            complete = False
        if complete:
            return path
    return None


def measured_row(model, run, evaluation):
    """Admit only saved, recomputable metrics on exactly the original clean Test."""
    import numpy as np

    from absa.core.evaluation import targets
    from experiment01.metrics import measure
    from training.data import read_split
    from transformer_absa.common import MODELS

    metric = json.loads((evaluation / "metrics.json").read_text())
    config = json.loads((run / "config.json").read_text())
    if not support.shared.is_complete(run) or config["model_name"] != model:
        raise ValueError("Benchmark requires a completed full run of the requested model")
    if config["revision"] != MODELS[model]["revision"] or metric["model"] != model:
        raise ValueError("Encoder revision/model differs from this benchmark")
    frame = read_split("experiments/exp01_main/clean_test.csv")
    ids = [
        r["sample_id"]
        for r in json.loads(Path("experiments/exp01_main/sample_ids.json").read_text())
        if r["retained"]
    ]
    with np.load(evaluation / "predictions.npz", allow_pickle=False) as pred:
        if (
            pred["sample_ids"].tolist() != ids
            or metric["evaluation_version"] != "exp01a-clean-v1"
            or metric["samples"] != len(ids)
        ):
            raise ValueError("Final population differs from frozen Experiment 1A Test")
        gcats, gsents = targets(frame.label)
        if not np.array_equal(gcats, pred["gold_aspects"]) or not np.array_equal(
            gsents, pred["gold_sentiments"]
        ):
            raise ValueError("Saved gold labels differ from frozen Test labels")
        actual = measure(gcats, gsents, pred["predicted_aspects"], pred["raw_sentiments"])
        for key, value in actual.items():
            if key != "per_aspect" and not np.isclose(value, metric[key], rtol=0, atol=1e-12):
                raise ValueError("Saved metric does not reproduce from predictions: " + key)
    columns = [
        "acd_micro_precision",
        "acd_micro_recall",
        "acd_micro_f1",
        "acd_macro_f1",
        "sc_gold_macro_f1",
        "pair_micro_precision",
        "pair_micro_recall",
        "pair_micro_f1",
        "review_exact_match_accuracy",
    ]
    return dict(
        model=model,
        run=str(run),
        evaluation=str(evaluation),
        samples=len(ids),
        evaluation_version=metric["evaluation_version"],
        **{k: metric[k] for k in columns},
        gpu=metric["hardware"].get("cuda_device"),
        device=metric["hardware"]["device"],
        inference_precision=metric["precision"],
        batch_size=metric["batch_size"],
        repeats=metric["repeats"],
        ms_per_review=metric["latency_end_to_end"]["amortized_ms_per_review"],
    )


def run_one(
    root,
    model,
    *,
    micro_batch,
    accumulation,
    num_workers,
    resume,
    fresh,
    cafebert_min_gib,
    evaluate_final,
    record,
):
    root = Path(root)
    selection = support.select_run(
        root,
        model,
        micro_batch=micro_batch,
        accumulation=accumulation,
        num_workers=num_workers,
        resume=resume,
        fresh=fresh,
    )
    run = selection["run"]
    record.update(
        run=str(run), reused_training=selection["reused"], resume=str(selection["resume"])
    )
    evaluation = completed_evaluation(root, run) if selection["reused"] else None
    if evaluation is not None and evaluate_final:
        record.update(stage="verify_existing_results", evaluation=str(evaluation))
        return measured_row(model, run, evaluation)
    if model == "cafebert" and not selection["reused"]:
        warning = cafebert_memory_warning(cafebert_min_gib)
        if warning:
            warnings.warn(warning)
            record.update(status="skipped_insufficient_gpu_memory", warning=warning)
            return None
    logs = root / "logs" / run.name
    logs.mkdir(parents=True, exist_ok=True)
    record.update(logs=str(logs), stage="setup")
    if not selection["reused"]:
        support.check_storage(root, model)
    support.shared.download_pretrained(model, log_directory=logs)
    protocol = support.shared.audited_protocol(model, log_directory=logs)
    record["protocol"] = str(protocol.resolve())
    (logs / ("batch_session_" + timestamp() + ".json")).write_text(json.dumps(record, indent=2))
    if not selection["reused"]:
        smoke = root / "smoke_tests" / (model + "_" + timestamp())
        record["stage"] = "cuda_smoke"
        support.shared.run_logged(
            support.training_command(
                model,
                smoke,
                micro_batch=micro_batch,
                accumulation=accumulation,
                num_workers=num_workers,
                smoke=True,
            ),
            logs / "smoke_train.log",
        )
        support.shared.run_logged(
            [sys.executable, "verify_transformer_smoke.py", "--run", smoke, "--device", "cuda"],
            logs / "smoke_reload.log",
        )
        support.shared.prune_verified_smoke(smoke)
        release_gpu()
        record["stage"] = "full_training"
        support.shared.run_logged(
            support.training_command(
                model,
                run,
                micro_batch=micro_batch,
                accumulation=accumulation,
                num_workers=num_workers,
                resume=selection["resume"],
            ),
            logs / "full_training.log",
        )
    if not support.shared.is_complete(run):
        raise RuntimeError("Full training did not complete; checkpoint/logs preserved")
    if not evaluate_final:
        record.update(status="trained_not_evaluated", stage="done")
        return None
    evaluation = root / "metrics" / run.name
    if evaluation.exists() and any(evaluation.iterdir()):
        evaluation = evaluation.with_name(evaluation.name + "_retry_" + timestamp())
    record.update(stage="final_evaluation", evaluation=str(evaluation))
    support.shared.run_logged(
        [
            sys.executable,
            "evaluate_transformer.py",
            "--run",
            run,
            "--output",
            evaluation,
            "--protocol",
            protocol,
            "--final-test",
            "--device",
            "cuda",
            "--batch-size",
            "1",
            "--repeats",
            "3",
        ],
        logs / "final_evaluation.log",
    )
    record["stage"] = "figures"
    support.shared.figures(run, evaluation)
    return measured_row(model, run, evaluation)


def save_progress(folder, records, rows):
    from transformer_absa.common import write_csv, write_json

    ordered = sorted(rows, key=lambda r: r["pair_micro_f1"], reverse=True)
    for name, value in [("model_status.json", records), ("benchmark.json", ordered)]:
        path = folder / name
        temporary = path.with_suffix(".tmp")
        write_json(temporary, value)
        temporary.replace(path)
    if ordered:
        temporary = folder / "benchmark.csv.tmp"
        write_csv(temporary, ordered)
        temporary.replace(folder / "benchmark.csv")


def run_sequence(
    root,
    models,
    *,
    profiles,
    num_workers=2,
    resume_from=None,
    fresh_models=(),
    cafebert_min_gib=12.0,
    evaluate_final=True,
    stop_on_error=False,
):
    selected = list(models)
    if not selected or len(selected) != len(set(selected)) or set(selected) - set(ORDER):
        raise ValueError("Select unique supported models from " + str(ORDER))
    selected = [model for model in ORDER if model in selected]
    for model in selected:
        batch, accum = profiles[model]
        if batch <= 0 or accum <= 0 or batch * accum != 16:
            raise ValueError("Every full profile must preserve effective batch 16")
    if cafebert_min_gib <= 0:
        raise ValueError("CafeBERT GPU guard must remain positive")
    root = Path(root)
    folder = root / "combined" / timestamp()
    folder.mkdir(parents=True, exist_ok=False)
    records, rows = [], []
    for model in selected:
        release_gpu()
        record = dict(model=model, status="running", stage="select_run", started_utc=timestamp())
        records.append(record)
        save_progress(folder, records, rows)
        print(f"\n===== {model}: sequential full fine-tuning / resume =====", flush=True)
        try:
            row = run_one(
                root,
                model,
                micro_batch=profiles[model][0],
                accumulation=profiles[model][1],
                num_workers=num_workers,
                resume=(resume_from or {}).get(model, "auto"),
                fresh=model in fresh_models,
                cafebert_min_gib=cafebert_min_gib,
                evaluate_final=evaluate_final,
                record=record,
            )
            if row is not None:
                rows.append(row)
                record.update(status="complete", stage="done")
        except KeyboardInterrupt:
            record.update(
                status="interrupted",
                error="User/runtime interruption; committed epoch checkpoint preserved",
            )
            raise
        except Exception as error:
            # Child OOM is a nonzero exit; inspect the actual persisted log, never infer from SIGKILL.
            name = {
                "cuda_smoke": "smoke_train.log",
                "full_training": "full_training.log",
                "final_evaluation": "final_evaluation.log",
            }.get(record["stage"])
            log = Path(record.get("logs", "")) / (name or "no_model_process_log")
            tail = log.read_text(errors="replace")[-20000:] if name and log.is_file() else ""
            gpu_oom = any(
                term in tail.lower()
                for term in [
                    "cuda out of memory",
                    "cuda error: out of memory",
                    "torch.outofmemoryerror",
                    "cublas_status_alloc_failed",
                ]
            )
            record.update(
                status="skipped_insufficient_gpu_memory"
                if model == "cafebert" and gpu_oom
                else "failed",
                error=f"{type(error).__name__}: {error}",
            )
            warnings.warn(
                f"{model}: {record['status']}; {record['error']}. Existing checkpoints/results retained; see {record.get('logs', folder)}"
            )
            if stop_on_error:
                raise
        finally:
            record["finished_utc"] = timestamp()
            release_gpu()
            save_progress(folder, records, rows)
    print("Persistent combined benchmark/status:", folder)
    return folder, rows, records
