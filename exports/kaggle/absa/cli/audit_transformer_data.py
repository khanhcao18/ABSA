"""Audit new tokenizers; version common IDs and recompute old metrics if overlaps grow."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from experiment01.metrics import measure
from training.data import read_split, sha256
from transformer_absa.common import MODELS, ROOT, write_csv, write_json
from transformer_absa.data import input_keys, overlap_positions, tokenize
from transformer_absa.preprocessing import TextProcessor


def run(args):
    a = Path(args.experiment_a)
    reference = json.loads((a / "dataset_audit.json").read_text())
    frames = {name: read_split(getattr(args, name)) for name in ("train", "dev")}
    for name in frames:
        if sha256(getattr(args, name)) != reference["split_hashes"][name]["sha256"]:
            raise ValueError("Train/Dev hash mismatch")
    test = read_split(a / "clean_test.csv")
    if sha256(a / "clean_test.csv") != reference["common_subset_sha256"]:
        raise ValueError("Experiment 1A frozen Test changed")
    ids = [r for r in json.loads((a / "sample_ids.json").read_text()) if r["retained"]]
    excluded = {}
    audits = {}
    unavailable = {}
    for name in args.models:
        spec = MODELS[name]
        print("Auditing tokenizer/preprocessing:", name, flush=True)
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                spec["identifier"],
                revision=spec["revision"],
                cache_dir=args.hf_cache,
                trust_remote_code=False,
                use_fast=name != "phobert",
            )
            processor = TextProcessor(
                spec["preprocessing"],
                ROOT / "cache/preprocessed.sqlite",
                args.vncorenlp_dir,
            )
            texts = {
                k: processor.process(list(frame.comment))
                for k, frame in {**frames, "test": test}.items()
            }
            keys = {
                k: input_keys(tokenize(v, tokenizer, args.max_length)) for k, v in texts.items()
            }
            dev_overlap = overlap_positions(
                texts["train"], texts["dev"], keys["train"], keys["dev"]
            )
            test_overlap = overlap_positions(
                texts["train"] + texts["dev"],
                texts["test"],
                keys["train"] + keys["dev"],
                keys["test"],
            )
            for i in test_overlap:
                excluded.setdefault(i, []).append(name + ":processed_text_or_input_ids")
            audits[name] = dict(
                identifier=spec["identifier"],
                revision=spec["revision"],
                max_length=args.max_length,
                preprocessing=processor.spec,
                preprocessing_signature=processor.signature,
                train_dev_overlap_positions=dev_overlap,
                additional_test_overlap_positions=test_overlap,
            )
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            unavailable[name] = dict(error_type=type(exc).__name__, reason=str(exc))
            print("  unavailable:", name, type(exc).__name__, flush=True)
    kept = [i for i in range(len(test)) if i not in excluded]
    retained_ids = [ids[i]["sample_id"] for i in kept]
    digest = hashlib.sha256(json.dumps(retained_ids).encode()).hexdigest()
    version = "exp01b-common-" + digest[:12] if excluded else "exp01a-clean-v1"
    output = ROOT / "protocols" / version
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        version=version,
        status="blocked_train_dev_overlap"
        if any(v["train_dev_overlap_positions"] for v in audits.values())
        else "verified_for_listed_encoders",
        experiment_a=str(a),
        parent_manifest_sha256=sha256(a / "sample_ids.json"),
        source_clean_test_sha256=sha256(a / "clean_test.csv"),
        retained_ids=retained_ids,
        retained_parent_positions=kept,
        additional_exclusions=[
            dict(sample_id=ids[i]["sample_id"], parent_position=i, reasons=r)
            for i, r in excluded.items()
        ],
        models=audits,
        unavailable=unavailable,
        max_length=args.max_length,
        note="No Test labels used in exclusions. Remaining rows share identical IDs for every benchmark model. Unavailable encoders are NOT certified by this manifest.",
    )
    # A version identity is its sample IDs; extending tokenizer audit coverage is separate evidence.
    audit_key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:8]
    path = output / ("audit_" + audit_key + ".json")
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError(
            "Existing protocol audit differs; choose a new experiment root instead of overwriting"
        )
    write_json(path, manifest)
    # The latest pointer only selects an immutable audit file; it never overwrites 1A.
    write_json(ROOT / "protocols/latest.json", dict(manifest=str(path), sha256=sha256(path)))
    filtered = test.iloc[kept]
    data_path = output / "clean_test.csv"
    if not data_path.exists():
        filtered.to_csv(data_path, index=False)
    write_csv(
        output / "retained_sample_ids.csv",
        [
            dict(sample_id=ids[i]["sample_id"], source_row_position=ids[i]["source_row_position"])
            for i in kept
        ],
    )
    if excluded:
        write_csv(output / "excluded_sample_ids.csv", manifest["additional_exclusions"])
    # Re-score actual frozen predictions, without retraining or retuning.
    results = []
    for row in json.loads((a / "benchmark.json").read_text()):
        data = np.load(a / "predictions" / f"{row['run']}.npz")
        assert data["sample_ids"].tolist() == [r["sample_id"] for r in ids]
        metrics = measure(
            data["gold_aspects"][kept],
            data["gold_sentiments"][kept],
            data["predicted_aspects"][kept],
            data["raw_sentiments"][kept],
        )
        metrics.pop("per_aspect")
        gc = data["gold_aspects"][kept].astype(bool)
        gs = data["gold_sentiments"][kept]
        ps = data["raw_sentiments"][kept]
        metrics.update(
            model=row["model"],
            run=row["run"],
            samples=len(kept),
            evaluation_version=version,
            sc_gold_accuracy=float((gs[gc] == ps[gc]).mean()),
            threshold=row["threshold"],
            prediction_source="Existing real 1A predictions, filtered to common IDs; no new inference timing",
        )
        results.append(metrics)
    write_json(output / "experiment1a_common_metrics.json", results)
    print(
        json.dumps(
            dict(
                manifest=str(path),
                retained=len(kept),
                extra_excluded=len(excluded),
                audited_models=list(audits),
                unavailable=list(unavailable),
            ),
            indent=2,
        )
    )
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--models", nargs="+", choices=list(MODELS), default=["phobert", "bamibert", "cafebert"]
    )
    p.add_argument("--train", default="experiments/splits/derived_seed42/train.csv")
    p.add_argument("--dev", default="experiments/splits/derived_seed42/dev.csv")
    p.add_argument("--experiment-a", default="experiments/exp01_main")
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--vncorenlp-dir", default=str(ROOT / "cache/vncorenlp"))
    p.add_argument("--hf-cache", default=str(ROOT / "cache/huggingface"))
    args = p.parse_args()
    if args.max_length < 4:
        p.error("max-length too short")
    run(args)


if __name__ == "__main__":
    main()
