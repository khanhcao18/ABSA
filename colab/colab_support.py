"""Colab paths and persistence around the shared CUDA trainer; no new model pipeline."""

import importlib.util
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

# Export has a flat helper; a regular Git clone has kaggle/kaggle_support.py.
_ROOT = Path(__file__).resolve().parent
if _ROOT.name == "colab":
    _ROOT = _ROOT.parent
_helper = next(
    p for p in (_ROOT / "kaggle_support.py", _ROOT / "kaggle/kaggle_support.py") if p.is_file()
)
_spec = importlib.util.spec_from_file_location("absa_shared_cuda_support", _helper)
shared = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(shared)


def authenticate():
    if not os.environ.get("HF_TOKEN"):
        try:
            from google.colab import userdata

            os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
        except Exception:
            print(
                "No accessible HF_TOKEN Secret; public downloads work, gated models need an approved Read token in Colab Secrets."
            )
    print("HF_TOKEN configured:", bool(os.environ.get("HF_TOKEN")))


def bind_protocols(drive_root):
    """Keep versioned tokenizer/leakage audits on Drive, never dataset caches."""
    destination = Path(drive_root) / "protocols"
    destination.mkdir(parents=True, exist_ok=True)
    local = Path("experiments/exp01b_sota/protocols")
    local.parent.mkdir(parents=True, exist_ok=True)
    if local.is_symlink():
        if local.resolve() != destination.resolve():
            raise ValueError("This runtime is already bound to another Drive protocol folder")
    elif local.exists():
        raise ValueError(
            "Existing local protocols preserved; use a fresh Colab runtime rather than replacing them"
        )
    else:
        local.symlink_to(destination.resolve(), target_is_directory=True)
    return destination


def install_missing(model):
    shared.install_missing(model, "requirements-colab.txt")


def training_command(
    model, output, *, micro_batch, accumulation, smoke=False, resume=None, num_workers=2
):
    command = shared.training_command(
        model,
        output,
        micro_batch=micro_batch,
        accumulation=accumulation,
        smoke=smoke,
        resume=resume,
        num_workers=num_workers,
    )
    command.append("--preserve-resume-pair")
    if smoke:
        command[command.index("--train-limit") + 1] = "64"
    return command


def select_run(
    drive_root, model, *, micro_batch, accumulation, num_workers=2, resume="auto", fresh=False
):
    """Reuse a completed matching run, otherwise resume into a new immutable attempt."""
    root = Path(drive_root)
    runs = root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    prefix = model + "_colab_seed42_"
    expected = dict(
        model_name=model,
        epochs=5,
        learning_rate=2e-5,
        batch_size=micro_batch,
        gradient_accumulation_steps=accumulation,
        seed=42,
        max_length=128,
        gradient_checkpointing=True,
        dynamic_padding=True,
        num_workers=num_workers,
        smoke=False,
        patience=2,
    )

    def compatible(run):
        path = run / "config.json"
        if not path.exists():
            return False
        config = json.loads(path.read_text())
        return (
            all(config.get(k) == v for k, v in expected.items())
            and config.get("precision") == "cuda_fp16_amp"
        )

    candidates = sorted(
        [p for p in runs.glob(prefix + "*") if p.is_dir() and compatible(p)], reverse=True
    )
    source = None
    if resume not in (None, "auto"):
        source = Path(resume)
        if not source.is_file() or source.name != "last.pt" or not compatible(source.parent):
            raise ValueError(
                "Explicit resume must be matching last.pt + sibling config/tokenizer/encoder/best files"
            )
    elif not fresh and resume == "auto" and candidates:
        latest = candidates[0]
        if shared.is_complete(latest):
            return dict(run=latest, resume=None, reused=True)
        if not (latest / "last.pt").exists():
            raise ValueError(
                "Latest run has no completed epoch checkpoint. Preserve it; set FRESH_RUN=True to restart explicitly."
            )
        source = latest / "last.pt"
    name = prefix + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run = runs / name
    if run.exists():
        raise ValueError("Attempt already exists; never overwrite")
    return dict(run=run, resume=source, reused=False)


def check_storage(drive_root, model):
    # Approximate peak on-disk footprint for best + last + atomic temporary last.
    from transformer_absa.common import MODELS

    params = MODELS[model]["estimated_encoder_parameters"]
    required = int(params * 4 * 7 * 1.15)
    free = shutil.disk_usage(drive_root).free
    print(
        f"Approximate per-run checkpoint write headroom: {required / 1024**3:.1f} GiB; mounted-filesystem reports {free / 1024**3:.1f} GiB free."
    )
    print(
        "Also check actual Drive account quota manually: mounted filesystem free space may not equal your account quota. Keep previous attempts until recovery is verified."
    )
    if free < required:
        raise RuntimeError("Insufficient reported disk headroom for resumable checkpoint writes")
    return required


def prepare_package(archive, repository):
    """Overlay only manifest-verified training files; preserve existing experiment output."""
    import tempfile
    import zipfile

    repository = Path(repository).resolve()
    marker = repository / ".colab_package_sha256"
    identity = shared.sha(archive)
    if marker.exists():
        if marker.read_text().strip() != identity:
            raise ValueError(
                "Different input package; start a fresh runtime, do not replace this runtime code"
            )
        return
    outputs = repository / "experiments/exp01b_sota"
    if any((outputs / n).exists() for n in ["runs", "metrics", "protocols"]):
        raise ValueError("Existing experiment outputs found in repository; package overlay refused")
    with tempfile.TemporaryDirectory() as temporary:
        temporary = Path(temporary)
        with zipfile.ZipFile(archive) as z:
            manifest = json.loads(z.read("PACKAGE_MANIFEST.json"))
            if set(z.namelist()) != set(manifest["files"]) | {"PACKAGE_MANIFEST.json"}:
                raise ValueError("Unexpected package members")
            for member in z.infolist():
                target = (temporary / member.filename).resolve()
                if (
                    not target.is_relative_to(temporary.resolve())
                    or (member.external_attr >> 16) & 0o170000 == 0o120000
                ):
                    raise ValueError("Unsafe package member")
            z.extractall(temporary)
        for relative, digest in manifest["files"].items():
            if shared.sha(temporary / relative) != digest:
                raise ValueError("Package hash mismatch: " + relative)
        repository.mkdir(parents=True, exist_ok=True)
        for name in [*manifest["files"], "PACKAGE_MANIFEST.json"]:
            destination = repository / name
            if not destination.resolve().is_relative_to(repository):
                raise ValueError("Unsafe destination")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(temporary / name, destination)
    marker.write_text(identity + "\n")
