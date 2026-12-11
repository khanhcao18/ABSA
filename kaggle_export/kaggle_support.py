"""Kaggle orchestration only: uses the existing trainer, metrics and predictor."""

import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_package(root="."):
    root = Path(root).resolve()
    manifest = json.loads((root / "PACKAGE_MANIFEST.json").read_text())
    for name, digest in manifest["files"].items():
        target = (root / name).resolve()
        if not target.is_relative_to(root) or not target.is_file() or sha(target) != digest:
            raise ValueError("Package integrity failure: " + name)
    # Data integrity is separate from rewritten portable metadata paths.
    import pandas as pd

    train = pd.read_csv(root / "experiments/splits/derived_seed42/train.csv")
    dev = pd.read_csv(root / "experiments/splits/derived_seed42/dev.csv")
    test = pd.read_csv(root / "experiments/exp01_main/clean_test.csv")
    ids = [
        r["sample_id"]
        for r in json.loads((root / "experiments/exp01_main/sample_ids.json").read_text())
        if r["retained"]
    ]
    assert (len(train), len(dev), len(test)) == (6813, 973, 2217)
    assert len(ids) == len(set(ids)) == len(test)
    from transformer_absa.engine import validate_split_identity

    validate_split_identity(
        dict(
            train=str(root / "experiments/splits/derived_seed42/train.csv"),
            dev=str(root / "experiments/splits/derived_seed42/dev.csv"),
            experiment_a=str(root / "experiments/exp01_main"),
        )
    )
    return dict(
        status="verified",
        train=len(train),
        dev=len(dev),
        clean_test=len(test),
        test_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
    )


def assert_cuda(platform="Kaggle"):
    import torch
    from packaging.version import Version

    if Version(torch.__version__.split("+")[0]) < Version("2.6"):
        raise RuntimeError(
            f"Existing PyTorch is too old. Select a recent {platform} GPU runtime; this package does not replace Torch/CUDA automatically."
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Enable a GPU accelerator before running smoke/full training; no CPU fallback."
        )
    print("Torch:", torch.__version__, "CUDA runtime:", torch.version.cuda)
    for i in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {properties.name}; {properties.total_memory / 1024**3:.1f} GiB")
    print(
        "Single-GPU full fine-tuning on cuda:0. Additional GPUs are NOT used; DDP is not implemented."
    )
    return dict(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        device_count=torch.cuda.device_count(),
        active_device=0,
    )


def install_missing(model, requirements="requirements-kaggle.txt"):
    """Install only incompatible/missing non-Torch requirements; retain Kaggle CUDA."""
    from packaging.requirements import Requirement

    before = importlib.metadata.version("torch")
    requested = []
    for line in Path(requirements).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            requested.append(line)
    if model == "phobert":
        requested.append("py_vncorenlp==0.1.4")
    missing = []
    for value in requested:
        req = Requirement(value)
        try:
            current = importlib.metadata.version(req.name)
        except importlib.metadata.PackageNotFoundError:
            current = None
        if current is None or current not in req.specifier:
            missing.append(value)
    if missing:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-cache-dir",
                *missing,
            ],
            check=True,
        )
    else:
        print("Required dependencies already compatible.")
    if importlib.metadata.version("torch") != before:
        raise RuntimeError("Torch unexpectedly changed; do not continue this runtime")
    if model == "phobert":
        if shutil.which("java") is None:
            subprocess.run(["apt-get", "update", "-qq"], check=True)
            subprocess.run(
                ["apt-get", "install", "-y", "-qq", "openjdk-17-jre-headless"], check=True
            )
        java = Path(shutil.which("java")).resolve()
        os.environ.setdefault("JAVA_HOME", str(java.parent.parent))
    print("Kept existing PyTorch:", before)


def authenticate():
    if not os.environ.get("HF_TOKEN"):
        try:
            from kaggle_secrets import UserSecretsClient

            token = UserSecretsClient().get_secret("HF_TOKEN")
            if token:
                os.environ["HF_TOKEN"] = token
        except Exception:
            print(
                "No accessible HF_TOKEN Secret. Public models can download; gated models require an approved account and a read token in Kaggle Secrets."
            )
    print("HF_TOKEN configured:", bool(os.environ.get("HF_TOKEN")))


def download_pretrained(model, log_directory="/kaggle/working/logs"):
    from huggingface_hub import snapshot_download

    from transformer_absa.common import MODELS, ROOT

    spec = MODELS[model]
    # Only one weight representation; CafeBERT has both .bin and safetensors.
    weight = "pytorch_model.bin" if model == "phobert" else "model.safetensors"
    result = snapshot_download(
        spec["identifier"],
        revision=spec["revision"],
        cache_dir=ROOT / "cache/huggingface",
        allow_patterns=[
            "config.json",
            "tokenizer*",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab.*",
            "merges.txt",
            "bpe.codes",
            "sentencepiece.bpe.model",
            weight,
        ],
        max_workers=1,
    )
    print("Pretrained snapshot ready:", spec["identifier"], spec["revision"])
    if model == "phobert":
        asset_manifest = ROOT / "cache/vncorenlp/assets.json"
        asset_manifest.parent.mkdir(parents=True, exist_ok=True)
        expected = Path("preprocessing/vncorenlp_assets.json")
        if not asset_manifest.exists():
            shutil.copyfile(expected, asset_manifest)
        if json.loads(asset_manifest.read_text()) != json.loads(expected.read_text()):
            raise ValueError("Segmenter manifest differs from frozen preprocessing assets")
        run_logged(
            [sys.executable, "-m", "absa.cli.setup_transformers", "--segmenter"],
            Path(log_directory) / "segmenter.log",
        )
    return result


def run_logged(command, log):
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    print("Running:", " ".join(map(str, command)), flush=True)
    with log.open("a") as output:
        process = subprocess.Popen(
            [str(v) for v in command],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                output.write(line)
                output.flush()
            code = process.wait()
        except KeyboardInterrupt:
            import signal

            process.send_signal(signal.SIGINT)
            process.wait()
            raise
        if code:
            raise subprocess.CalledProcessError(code, command)


def audited_protocol(model, log_directory="/kaggle/working/logs"):
    from transformer_absa.common import ROOT

    run_logged(
        [sys.executable, "-m", "absa.cli.audit_transformer_data", "--models", model],
        Path(log_directory) / (model + "_data_audit.log"),
    )
    pointer = json.loads((ROOT / "protocols/latest.json").read_text())
    manifest = Path(pointer["manifest"])
    protocol = json.loads(manifest.read_text())
    if protocol["status"] != "verified_for_listed_encoders" or model not in protocol["models"]:
        raise RuntimeError(
            "Model preprocessing not certified; inspect the audit. No full training."
        )
    if protocol["additional_exclusions"]:
        raise RuntimeError(
            "New leakage changes frozen Test IDs. A versioned proposal and re-scored 1A baseline results were saved. Re-evaluate all affected models before comparing. Do not silently continue the frozen benchmark."
        )
    return manifest


def training_command(
    model,
    output,
    *,
    smoke=False,
    precision="fp16",
    micro_batch=None,
    accumulation=None,
    resume=None,
    num_workers=2,
):
    # Full T4 profiles retain effective batch 16. Smoke uses 16 real samples/16 updates.
    batch = micro_batch or (1 if model == "cafebert" or smoke else 8)
    accum = accumulation or (1 if smoke else 16 // batch)
    command = [
        sys.executable,
        "-u",
        "-m",
        "absa.cli.train_transformer",
        "--model-name",
        model,
        "--output",
        str(output),
        "--epochs",
        "1" if smoke else "5",
        "--learning-rate",
        "2e-5",
        "--batch-size",
        str(batch),
        "--gradient-accumulation-steps",
        str(accum),
        "--max-length",
        "128",
        "--weight-decay",
        "0.01",
        "--warmup-ratio",
        "0.1",
        "--sentiment-loss-weight",
        "1",
        "--clip-norm",
        "1",
        "--dropout",
        "0.1",
        "--seed",
        "42",
        "--patience",
        "2",
        "--device",
        "cuda",
        "--precision",
        precision,
        "--dynamic-padding",
        "--num-workers",
        str(num_workers),
        "--gradient-checkpointing",
    ]
    if smoke:
        command += ["--smoke", "--train-limit", "16", "--dev-limit", "8"]
    if resume:
        command += ["--resume", str(resume)]
    return command


def is_complete(run):
    run = Path(run)
    try:
        state = json.loads((run / "status.json").read_text())
        config = json.loads((run / "config.json").read_text())
        history = json.loads((run / "history.json").read_text())
        return (
            state["status"] == "complete"
            and not config["smoke"]
            and len(history) == state["completed_epochs"]
            and (run / "best.pt").is_file()
            and (run / "last.pt").is_file()
        )
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return False


def prune_verified_smoke(run):
    """Delete only the new notebook's verified smoke tensors, retain real evidence/logs."""
    run = Path(run)
    replay = json.loads((run / "reload_cuda.json").read_text())
    if replay["status"] != "passed":
        raise ValueError("Smoke did not verify; preserve all diagnostic files")
    deleted = []
    for name in ("best.pt", "last.pt"):
        target = run / name
        if target.exists():
            target.unlink()
            deleted.append(name)
    (run / "checkpoint_cleanup.json").write_text(
        json.dumps(
            dict(
                reason="Saved and reloaded successfully; tensors removed before full training to avoid duplicate large artifacts",
                deleted=deleted,
            ),
            indent=2,
        )
        + "\n"
    )


def figures(run, evaluation):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    run, evaluation = Path(run), Path(evaluation)
    destination = evaluation / "figures"
    destination.mkdir(exist_ok=True)
    frame = pd.read_csv(run / "history.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    axes[0].plot(frame.epoch, frame.train_loss, label="Train")
    axes[0].plot(frame.epoch, frame.val_loss, label="Dev")
    axes[0].legend()
    axes[1].plot(frame.epoch, frame.val_pair_micro_f1 * 100)
    axes[2].plot(frame.epoch, frame.val_acd_macro_f1 * 100)
    for ax, title in zip(axes, ["Loss", "Dev pair micro F1 (%)", "Dev ACD macro F1 (%)"]):
        ax.set(title=title, xlabel="Epoch", xticks=list(frame.epoch))
    for suffix in ("png", "pdf"):
        fig.savefig(destination / ("training_curves." + suffix), dpi=300, bbox_inches="tight")
    plt.close(fig)
    data = json.loads((evaluation / "confusion.json").read_text())
    matrix = np.asarray(data["gold_aspect_sc"])[:3]
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(matrix, cmap="Blues", aspect="auto")
    ax.set(
        xticks=range(5),
        xticklabels=data["labels"],
        yticks=range(3),
        yticklabels=data["labels"][:3],
        xlabel="Predicted",
        ylabel="Gold",
        title="SC on gold aspects",
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.colorbar(im, ax=ax)
    for suffix in ("png", "pdf"):
        fig.savefig(destination / ("sentiment_confusion." + suffix), dpi=300, bbox_inches="tight")
    plt.close(fig)
    # Compare only same frozen IDs; these are actual 1A measurements, not literature values.
    from transformer_absa.evaluation import load_protocol

    path, protocol = load_protocol()
    rows = json.loads((path.parent / "experiment1a_common_metrics.json").read_text())
    result = json.loads((evaluation / "metrics.json").read_text())
    if result["evaluation_version"] != protocol["version"]:
        raise ValueError("Comparison population mismatch")
    rows.append(result)
    compact = [
        {
            k: r.get(k)
            for k in [
                "model",
                "samples",
                "evaluation_version",
                "acd_micro_f1",
                "acd_macro_f1",
                "sc_gold_accuracy",
                "sc_gold_macro_f1",
                "pair_micro_f1",
                "review_exact_match_accuracy",
            ]
        }
        for r in rows
    ]
    from transformer_absa.common import write_csv, write_json

    write_json(evaluation / "comparison_1c.json", compact)
    write_csv(evaluation / "comparison_1c.csv", compact)


def results_archive(run, evaluation, destination, *, include_resume=False, log_directory=None):
    run, evaluation, destination = Path(run), Path(evaluation), Path(destination)
    if destination.exists():
        raise ValueError("Results archive already exists; choose a new name")
    if not is_complete(run):
        raise ValueError("Only completed full runs may be packaged as results")
    if json.loads((evaluation / "status.json").read_text()).get("status") != "complete":
        raise ValueError("Final evaluation is incomplete")
    entries = {}
    for folder, prefix in [(run, "run"), (evaluation, "evaluation")]:
        for path in folder.rglob("*"):
            if path.is_file() and not (path.name == "last.pt" and not include_resume):
                entries[prefix + "/" + str(path.relative_to(folder))] = path
    if log_directory:
        for path in Path(log_directory).glob("*.log"):
            entries["logs/" + path.name] = path
    entries = {
        k: p
        for k, p in entries.items()
        if not any(part in (".cache", "cache", ".git", ".venv") for part in Path(k).parts)
    }
    size = sum(p.stat().st_size for p in entries.values())
    if shutil.disk_usage(destination.parent).free < size * 1.05:
        raise RuntimeError(
            "Insufficient space for an additional archive. Exclude resume state or download files directly."
        )
    manifest = dict(
        schema_version=1,
        model=json.loads((run / "config.json").read_text())["model_name"],
        run_id=run.name,
        includes_resume=include_resume,
        files={name: sha(path) for name, path in entries.items()},
        local_layout="Import run/ into exp01b_sota/runs/<run_id>, evaluation/ into exp01b_sota/metrics/<run_id>; use kaggle/import_results.py",
    )
    with zipfile.ZipFile(
        destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
    ) as archive:
        for name, path in entries.items():
            archive.write(path, name)
        archive.writestr("RESULTS_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    return destination
