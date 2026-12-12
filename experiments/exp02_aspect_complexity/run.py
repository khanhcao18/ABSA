"""Stratify frozen Experiment 1 Test predictions without training or threshold tuning."""

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from absa.models.svm import ASPECTS
from experiments.exp02_aspect_complexity.evaluation import (
    GROUPS,
    METRICS,
    load_population,
    load_predictions,
    performance_drops,
    read_json,
    score_rows,
    sha256,
    verify_files,
)
from experiments.exp02_aspect_complexity.reporting import charts, report

ROOT = Path(__file__).resolve().parents[2]
BASE = Path("experiments/exp02_aspect_complexity")


def save_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def output_directory(root, requested):
    allowed = root.resolve() / BASE / "results"
    path = (root / requested).resolve()
    if not path.is_relative_to(allowed) or path == allowed:
        raise ValueError(f"Output must be a new directory inside {allowed}")
    if path.exists():
        raise ValueError("Output already exists; choose a fresh run name (no overwrites).")
    return path


def run(root, manifest_path, requested):
    output = output_directory(root, requested)
    manifest = read_json(manifest_path)
    if manifest["schema_version"] != 1 or not manifest["models"]:
        raise ValueError("Expected schema_version=1 and at least one frozen model")
    if len({m["id"] for m in manifest["models"]}) != len(manifest["models"]):
        raise ValueError("Duplicate model IDs")
    frozen = manifest["frozen_files"]
    required = [manifest["dataset"][k] for k in ("csv", "raw_csv", "sample_ids")]
    for model in manifest["models"]:
        required.extend([model["metrics"], model["predictions"]])
        for artifact in model["artifacts"]:
            required.append(artifact["path"])
            if frozen.get(artifact["path"]) != artifact["sha256"]:
                raise ValueError("Manifest checkpoint hashes disagree")
        if model["kind"] == "transformer":
            run_path = Path(model["training_run"])
            required.extend(str(run_path / n) for n in ("best.json", "config.json", "status.json"))
            config = read_json(root / run_path / "config.json")
            required.extend(str(run_path / "tokenizer" / n) for n in config["tokenizer_hashes"])
    if any(p not in frozen for p in required):
        raise ValueError("Manifest must freeze all data, predictions, checkpoints, and metadata")
    if manifest["dataset"]["sha256"] != frozen[manifest["dataset"]["csv"]]:
        raise ValueError("Manifest Test data hashes disagree")
    print(
        "Validating frozen data, checkpoints, predictions, and preprocessing provenance...",
        flush=True,
    )
    verified = verify_files(root, frozen)
    frame, assignments, gc, gs, ids = load_population(root, manifest)
    masks = {g: assignments.group.to_numpy() == g for g in GROUPS}
    group_rows, overall_rows, checks, model_rows = [], [], [], []
    for model in manifest["models"]:
        pc, ps, overall = load_predictions(root, model, manifest["dataset"], assignments, gc, gs)
        for group, mask in masks.items():
            group_rows.append(score_rows(model, group, mask, gc, gs, pc, ps))
        overall_rows.append(
            score_rows(
                model, "all_common_test_including_no_aspect", np.ones(len(gc), bool), gc, gs, pc, ps
            )
        )
        checks.append(
            dict(
                model=model["name"],
                overall_matches_exp1=True,
                gold_alignment=True,
                saved_decisions_verified=True,
                overall={k: overall[k] for k in METRICS},
            )
        )
        model_rows.append(
            dict(
                model_id=model["id"],
                model=model["name"],
                kind=model["kind"],
                decision_rule=model["decision_rule"],
                checkpoint=";".join(a["path"] for a in model["artifacts"]),
                predictions=model["predictions"],
                metrics=model["metrics"],
                caveat=model["caveat"],
            )
        )
        print(f"Validated and scored: {model['name']}", flush=True)
    # Fail before creating output if any model does not reproduce Experiment 1.
    verify_files(root, frozen)
    output.mkdir(parents=True)
    (output / "groups").mkdir()
    counts, support = [], []
    for group in [*GROUPS, "excluded"]:
        mask = assignments.group.to_numpy() == group
        count = int(mask.sum())
        counts.append(
            dict(
                group=group,
                description=GROUPS.get(group, "No supported gold aspect"),
                samples=count,
                pct_common_test=100 * count / len(gc),
                pct_eligible=100 * count / int((assignments.group != "excluded").sum())
                if group != "excluded" and (assignments.group != "excluded").any()
                else None,
                gold_pairs=int(gc[mask].sum()),
                positive_pairs=int((gs[mask] == 0).sum()),
                negative_pairs=int((gs[mask] == 1).sum()),
                neutral_pairs=int((gs[mask] == 2).sum()),
            )
        )
        if group in GROUPS:
            export = (
                assignments.loc[mask]
                .reset_index(drop=True)
                .join(frame.loc[mask].reset_index(drop=True))
            )
            export.to_csv(output / "groups" / f"group_{group}.csv", index=False)
            for j, aspect in enumerate(ASPECTS):
                support.append(
                    dict(
                        group=group,
                        aspect=aspect,
                        gold_pairs=int(gc[mask, j].sum()),
                        positive_pairs=int((gs[mask, j] == 0).sum()),
                        negative_pairs=int((gs[mask, j] == 1).sum()),
                        neutral_pairs=int((gs[mask, j] == 2).sum()),
                    )
                )
    tables = {
        "group_counts": counts,
        "group_assignments": assignments,
        "excluded_samples": assignments[assignments.group == "excluded"],
        "previously_excluded_from_exp1": [r for r in ids if not r["retained"]],
        "group_metrics": group_rows,
        "performance_drop_A_to_C": performance_drops(group_rows),
        "overall_metrics": overall_rows,
        "models": model_rows,
        "gold_support_by_aspect": support,
    }
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)
    protocol = dict(
        experiment="Experiment 2: Impact of Aspect Complexity on Model Performance",
        created_utc=datetime.now(timezone.utc).isoformat(),
        mode="Read-only re-scoring of frozen Experiment 1 per-review predictions",
        population=manifest["population_note"],
        raw_test_samples=len(ids),
        common_test_samples=len(gc),
        previously_excluded_samples=sum(not r["retained"] for r in ids),
        eligible_samples=int((assignments.group != "excluded").sum()),
        no_supported_aspect_samples=int((assignments.group == "excluded").sum()),
        group_definitions=GROUPS,
        group_basis="Distinct supported GOLD aspects and their GOLD sentiments only",
        metric_implementation="experiment01.metrics.measure",
        metric_csv_scale="0..100 percent",
        sc_gold="Macro F1 over raw SC predictions on gold-present aspects, fixed labels [0,1,2], zero_division=0",
        pair="Correct detected aspect and sentiment; unresolved SVM sentiment=-1 is an incorrect predicted pair",
        drop="A minus C in percentage points; negative is improvement; relative drop is (A-C)/A*100",
        empty_groups="Metric NA; relative drop NA when A=0; no imputation",
        trained=False,
        thresholds_tuned=False,
        preprocessing="Inherited unchanged through exact archived predictions",
        limitations=manifest["limitations"],
        versions=dict(
            python=sys.version.split()[0],
            numpy=np.__version__,
            pandas=pd.__version__,
            sklearn=sklearn.__version__,
            platform=platform.platform(),
        ),
    )
    save_json(output / "source_manifest.json", manifest)
    save_json(output / "protocol.json", protocol)
    charts(output, counts, group_rows, tables["performance_drop_A_to_C"])
    report(output, counts, group_rows, tables["performance_drop_A_to_C"], protocol)
    verify_files(root, frozen)
    save_json(
        output / "validation.json",
        dict(
            status="complete",
            frozen_files_verified_before_and_after=verified,
            source_manifest_sha256=sha256(manifest_path),
            experiment1_inputs_unchanged=True,
            retrained=False,
            test_threshold_tuning=False,
            models=checks,
        ),
    )
    print(f"Saved Experiment 2: {output}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=BASE / "models.json")
    parser.add_argument(
        "--output",
        type=Path,
        default=BASE / "results" / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S%fZ"),
    )
    args = parser.parse_args()
    run(ROOT, ROOT / args.manifest, args.output)


if __name__ == "__main__":
    main()
