"""Import a verified Kaggle result ZIP without replacing any local experiment."""

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def import_results(archive, destination):
    # Works both as `python kaggle/import_results.py` locally and at export root.
    for candidate in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]):
        if (candidate / "transformer_absa").is_dir():
            sys.path.insert(0, str(candidate))
            break
    destination = Path(destination)
    with zipfile.ZipFile(archive) as source, tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary).resolve()
        for member in source.infolist():
            path = (work / member.filename).resolve()
            if (
                not path.is_relative_to(work)
                or member.filename.startswith("/")
                or (member.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise ValueError("Unsafe ZIP member")
        source.extractall(work)
        manifest = json.loads((work / "RESULTS_MANIFEST.json").read_text())
        name = manifest["run_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("Invalid run ID")
        for relative, digest in manifest["files"].items():
            file = (work / relative).resolve()
            if not file.is_relative_to(work) or sha(file) != digest:
                raise ValueError("Result integrity check failed: " + relative)
        run = destination / "runs" / name
        metrics = destination / "metrics" / name
        if run.exists() or metrics.exists():
            raise ValueError("Destination run/metrics already exists; nothing overwritten")
        # Validate local population and metric definitions before installing any new run.
        import numpy as np

        from absa.core.evaluation import targets
        from experiment01.metrics import measure
        from transformer_absa.evaluation import frozen_frame, load_protocol

        protocol_path, protocol = load_protocol()
        frame, ids, _ = frozen_frame(protocol_path, protocol)
        data = np.load(work / "evaluation/predictions.npz")
        if data["sample_ids"].tolist() != ids:
            raise ValueError(
                "Kaggle Test IDs differ from local common protocol; do not merge benchmark scores"
            )
        gold_aspects, gold_sentiments = targets(frame.label)
        if not np.array_equal(data["gold_aspects"], gold_aspects) or not np.array_equal(
            data["gold_sentiments"], gold_sentiments
        ):
            raise ValueError("Kaggle gold labels differ from frozen local Test labels")
        recorded = json.loads((work / "evaluation/metrics.json").read_text())
        if recorded["evaluation_version"] != protocol["version"] or recorded["samples"] != len(ids):
            raise ValueError("Kaggle evaluation protocol differs from local protocol")
        if recorded["checkpoint_sha256"] != sha(work / "run/best.pt"):
            raise ValueError("Evaluated checkpoint differs from imported checkpoint")
        actual = measure(
            data["gold_aspects"],
            data["gold_sentiments"],
            data["predicted_aspects"],
            data["raw_sentiments"],
        )
        if any(
            not np.isclose(v, recorded[k], rtol=0, atol=1e-12)
            for k, v in actual.items()
            if k != "per_aspect"
        ):
            raise ValueError("Kaggle metrics do not match saved predictions")
        run.parent.mkdir(parents=True, exist_ok=True)
        metrics.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(work / "run", run)
        shutil.copytree(work / "evaluation", metrics)
        if (work / "logs").exists():
            shutil.copytree(work / "logs", metrics / "kaggle_logs")
        shutil.copyfile(work / "RESULTS_MANIFEST.json", metrics / "KAGGLE_RESULTS_MANIFEST.json")
        print("Imported preserved checkpoint:", run)
        print("Imported 1C-compatible metrics/predictions:", metrics)
        print(
            "For fresh local inference, use --train-reference/--dev-reference and --vncorenlp-dir; imported checkpoint bytes were not rewritten."
        )
        return run, metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--destination", type=Path, default=Path("experiments/exp01b_sota"))
    args = p.parse_args()
    import_results(args.archive, args.destination)
