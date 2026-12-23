"""Notebook helpers for persistent, versioned PhoBERT runs on Colab."""

import codecs
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def choose_attempt(job, recipe, bundle_sha256, input_signature, resume_from=""):
    """Resume only the same recipe/source/input version; never overwrite an attempt."""
    job = Path(job)
    request = dict(recipe=recipe, bundle_sha256=bundle_sha256, input_signature=input_signature)
    recorded = job / "recipe.json"
    if recorded.exists() and json.loads(recorded.read_text()) != request:
        raise ValueError("Recipe, source or preprocessing changed. Choose a new RUN_NAME.")
    job.mkdir(parents=True, exist_ok=True)
    if not recorded.exists():
        write_json(recorded, request)
    previous = None
    if resume_from:
        previous = Path(resume_from)
        if previous.name == "last.pt":
            previous = previous.parent
        if not previous.is_dir():
            raise FileNotFoundError(f"Resume directory not found: {previous}")
        previous_request = previous.parent / "request.json"
        if not previous_request.is_file() or json.loads(previous_request.read_text()) != request:
            raise ValueError(
                "Resume source has no matching notebook request. Use the original notebook/recipe."
            )
    elif (job / "latest.json").exists():
        latest = json.loads((job / "latest.json").read_text())
        previous = Path(latest["run"])
        # A resumed attempt can itself stop before its first saved epoch. Keep
        # following its original committed checkpoint instead of restarting.
        if not (previous / "last.pt").is_file() and latest.get("resume"):
            checkpoint = Path(latest["resume"])
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Previous committed checkpoint is missing: {checkpoint}")
            previous = checkpoint.parent
    resume = None
    if previous:
        status_file = previous / "status.json"
        try:
            status = json.loads(status_file.read_text()) if status_file.exists() else {}
        except json.JSONDecodeError:
            # A disconnect can interrupt status publication; the trainer still
            # validates the committed checkpoint pair before it resumes.
            status = {}
        if status.get("status") == "complete":
            if not all((previous / p).is_file() for p in ("best.pt", "last.pt", "config.json")):
                raise ValueError(
                    "Completed run is missing required files; inspect the Drive folder."
                )
            return dict(action="complete", output=str(previous), resume=None)
        if (previous / "last.pt").is_file():
            if (
                not (previous / "best.pt").is_file()
                and not (previous / "previous_best.pt").is_file()
            ):
                raise ValueError(
                    "Resume checkpoint has no paired best.pt; preserve and inspect the run."
                )
            resume = str(previous / "last.pt")
        elif resume_from:
            raise ValueError(
                "No last.pt in the selected resume directory; no epoch checkpoint exists yet."
            )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + f"_{time.time_ns()}"
    attempt = job / "attempts" / stamp
    attempt.mkdir(parents=True, exist_ok=False)
    write_json(attempt / "request.json", request)
    output = attempt / "train"
    write_json(
        job / "latest.json",
        dict(run=str(output), request=str(attempt / "request.json"), resume=resume),
    )
    return dict(action="resume" if resume else "new", output=str(output), resume=resume)


def training_command(project, output, recipe, paths, resume=None, smoke=False):
    project = Path(project)
    command = [
        sys.executable,
        "-u",
        "-m",
        "absa",
        "train-transformer",
        "--model-name",
        "phobert",
        "--train",
        str(project / "experiments/splits/augmented_v1/train.csv"),
        "--dev",
        str(project / "experiments/splits/augmented_v1/dev.csv"),
        "--data-manifest",
        str(project / "experiments/splits/augmented_v1/manifest.json"),
        "--experiment-a",
        str(project / "experiments/exp01_main"),
        "--output",
        str(output),
        "--epochs",
        "1" if smoke else str(recipe["epochs"]),
        "--learning-rate",
        str(recipe["learning_rate"]),
        "--batch-size",
        str(recipe["batch_size"]),
        "--gradient-accumulation-steps",
        str(recipe["gradient_accumulation_steps"]),
        "--max-length",
        str(recipe["max_length"]),
        "--patience",
        str(recipe["patience"]),
        "--precision",
        recipe["precision"],
        "--device",
        "cuda",
        "--weight-decay",
        "0.01",
        "--warmup-ratio",
        "0.1",
        "--dropout",
        "0.1",
        "--clip-norm",
        "1",
        "--sentiment-loss-weight",
        "1",
        "--seed",
        "42",
        "--threads",
        "2",
        "--gradient-checkpointing",
        "--preserve-resume-pair",
        "--vncorenlp-dir",
        str(paths["vncorenlp"]),
        "--text-cache",
        str(paths["text_cache"]),
        "--hf-cache",
        str(paths["hf_cache"]),
    ]
    if smoke:
        command.extend(["--smoke", "--train-limit", "32", "--dev-limit", "8"])
    if resume:
        command.extend(["--resume", str(resume)])
    return command


def execute(command, cwd, log_path, env=None):
    """Keep one notebook output panel while retaining the complete raw log on Drive."""
    import html

    from IPython.display import HTML, display

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = display(HTML("<pre>Đang chạy…</pre>"), display_id=True)
    lines, current = deque(maxlen=16), ""
    refreshed = 0.0
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def show():
        nonlocal refreshed
        visible = "\n".join([*lines, current])
        visible = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", visible)
        handle.update(HTML("<pre style='white-space:pre-wrap'>" + html.escape(visible) + "</pre>"))
        refreshed = time.monotonic()

    # Credentials remain in the process environment, never in command/log text.
    process_env = dict(
        os.environ,
        PYTHONUNBUFFERED="1",
        TOKENIZERS_PARALLELISM="false",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    process_env.update(env or {})
    with (
        log_path.open("ab") as log,
        subprocess.Popen(
            command,
            cwd=cwd,
            env=process_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as process,
    ):
        last_flush = time.monotonic()
        try:
            for chunk in iter(lambda: process.stdout.read1(8192), b""):
                log.write(chunk)
                text = decoder.decode(chunk)
                for char in text:
                    if char == "\r":
                        current = ""
                    elif char == "\n":
                        lines.append(current)
                        current = ""
                    else:
                        current += char
                if time.monotonic() - refreshed > 0.5:
                    show()
                if time.monotonic() - last_flush > 5:
                    log.flush()
                    last_flush = time.monotonic()
            current += decoder.decode(b"", final=True)
            code = process.wait()
            log.flush()
            show()
        except KeyboardInterrupt:
            import signal

            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait()
            log.flush()
            raise
    if code:
        raise subprocess.CalledProcessError(code, command)


def verify_bundle(project, manifest):
    root = Path(project)
    for relative, digest in manifest["files"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError(f"Invalid bundle path: {relative}")
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Bundle file changed: {relative}")
