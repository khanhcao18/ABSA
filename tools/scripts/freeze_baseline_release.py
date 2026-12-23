"""Maintainer tool: freeze the shared baseline code, tokenizer and prepared data."""

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from absa.training.config import (  # noqa: E402
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_PATIENCE,
    DEFAULT_RUN_TAG,
    DEFAULT_WEIGHT_DECAY,
    NEURAL_TRAINING_PROFILE,
)
from absa.transformer_absa import config as bert_config  # noqa: E402


def freeze(output, make_zip=True):
    output = Path(output)
    files = set()
    for pattern in [
        "absa/**/*.py",
        "absa/**/*.css",
        "absa/app/*.json",
        "absa/app/examples/*.csv",
        "tools/requirements/*.txt",
        "data/tokenizers/bkai-vietnamese-bi-encoder/*",
        "experiments/splits/augmented_v1/*",
    ]:
        files.update(p for p in ROOT.glob(pattern) if p.is_file())
    for relative in [
        ".gitattributes",
        "main.py",
        "README.md",
        "pyproject.toml",
        "requirements.txt",
        "tools/scripts/verify_baseline_code.py",
        "tools/scripts/train_baseline_group.py",
        "tools/scripts/train_bert.py",
        "tools/scripts/build_phobert_colab.py",
        "tools/notebooks/PhoBERT_Colab.ipynb",
        "tools/notebooks/phobert_colab_runtime.py",
        "tools/scripts/prepare_baseline_data.py",
        "tools/scripts/freeze_baseline_release.py",
        "tools/tests/test_neural_padding.py",
        "tools/tests/test_shared_baseline_training.py",
        "tools/tests/test_neural_learning.py",
        "tools/tests/test_training.py",
        "tools/tests/test_transformer_absa.py",
        "tools/tests/test_shared_bert_training.py",
        "tools/tests/test_phobert_colab.py",
        "tools/tests/test_inference.py",
        "tools/tests/test_serving_baselines.py",
        "tools/tests/test_app.py",
        "tools/tests/test_workflows.py",
        "tools/archive/optional_tools.zip",
        "tools/archive/source_snapshots.zip",
        "docs/TRAINING.md",
        "docs/BERT_SHARED_TRAINING.md",
        "docs/WEB_BASELINES.md",
        "docs/BASELINE_PADDING_V2.md",
        "docs/BASELINE_ARCHITECTURE_REVIEW.md",
        "experiments/splits/derived_seed42/train.csv",
        "experiments/splits/derived_seed42/dev.csv",
        "data/datasets/supplemental/Synthetic_10k.csv",
        "experiments/exp01_main/clean_test.csv",
        "experiments/data_audits/synthetic_10k/manual_flags.csv",
        "experiments/pilots/neural_wd0_v1/validation.json",
        "experiments/exp01b_sota/README.md",
        "experiments/exp01b_sota/augmented_v1_training_inputs.json",
    ]:
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        files.add(path)
    dataset = json.loads((ROOT / "experiments/splits/augmented_v1/manifest.json").read_text())
    tokenizer = json.loads(
        (ROOT / "data/tokenizers/bkai-vietnamese-bi-encoder/manifest.json").read_text()
    )
    manifest = {
        "release_id": "baseline-padding-v2-wd0-lr3e4-es5-v1",
        "padding_semantics": "masked-v2",
        "training_profile": NEURAL_TRAINING_PROFILE,
        "neural_training_defaults": dict(
            optimizer="Adam",
            batch_size=DEFAULT_BATCH_SIZE,
            learning_rate=DEFAULT_LEARNING_RATE,
            weight_decay=DEFAULT_WEIGHT_DECAY,
            patience=DEFAULT_PATIENCE,
            selection_metric="acd_per_aspect_positive_macro_f1",
            run_tag=DEFAULT_RUN_TAG,
        ),
        "bert_training_defaults": dict(
            models=list(bert_config.SHARED_MODELS),
            learning_rate=bert_config.DEFAULT_LEARNING_RATE,
            patience=bert_config.DEFAULT_PATIENCE,
            epochs=bert_config.DEFAULT_EPOCHS,
            run_tag=bert_config.DEFAULT_RUN_TAG,
            selection_metric="Dev threshold-optimized pair_micro_f1",
            optimizer="AdamW",
            weight_decay=0.01,
            batch_size=8,
            gradient_accumulation_steps=2,
            max_length=128,
        ),
        "legacy_checkpoint_semantics": "legacy-v1",
        "dataset_id": dataset["dataset_id"],
        "rows": dataset["rows"],
        "roles": {
            "mine": ["SVM", "LSTM Raw", "LSTM + Attention"],
            "joint": ["Joint Model Share", "Joint Model w/o Share"],
        },
        "shared_inputs": {
            "train": "experiments/splits/augmented_v1/train.csv",
            "dev": "experiments/splits/augmented_v1/dev.csv",
            "tokenizer": "data/tokenizers/bkai-vietnamese-bi-encoder",
        },
        "tokenizer": tokenizer,
        "annotation_policy": dataset["annotation_policy"],
        "files": {
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "code_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    if make_zip:
        archive = output / "baseline-padding-v2-ready.zip"
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted(files):
                z.write(path, "ABSA/" + path.relative_to(ROOT).as_posix())
            z.write(manifest_path, "ABSA/experiments/baseline_padding_v2/code_manifest.json")
        payload = buffer.getvalue()
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            if z.testzip() is not None:
                raise ValueError("Generated training snapshot ZIP failed its integrity check.")
        temporary = archive.with_suffix(".zip.tmp")
        temporary.write_bytes(payload)
        if temporary.read_bytes() != payload:
            raise OSError("Written training snapshot differs from the verified ZIP payload.")
        temporary.replace(archive)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/baseline_padding_v2")
    parser.add_argument("--no-zip", action="store_true")
    args = parser.parse_args()
    manifest = freeze(args.output, make_zip=not args.no_zip)
    print(
        f"Frozen {manifest['release_id']}: {len(manifest['files'])} files; Train={manifest['rows']['train']}, Dev={manifest['rows']['dev']}."
    )


if __name__ == "__main__":
    main()
