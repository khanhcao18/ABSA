"""Artifact helpers and the canonical Experiment 1B model registry."""

import csv
import json
from pathlib import Path

MODELS = {
    "phobert": dict(
        identifier="vinai/phobert-base-v2",
        revision="86cd7fd4c148980922ac11a2cf5e257f2ba639e1",
        preprocessing="vncorenlp_wseg",
        license="AGPL-3.0",
        estimated_encoder_parameters=134400000,
    ),
    "bamibert": dict(
        identifier="Qualcomm-AI-Research/BamiBERT",
        revision="57bc1340debbe4e348ec549047a763caebe4a977",
        preprocessing="raw_nfc",
        license="BSD-3-Clause-Clear + Qualcomm Responsible AI License",
        estimated_encoder_parameters=102400000,
    ),
    "cafebert": dict(
        identifier="uitnlp/CafeBERT",
        revision="af76fcf2a04096b2b54b348a3e4eb48253c93c5d",
        preprocessing="raw_nfc",
        license="Apache-2.0",
        estimated_encoder_parameters=558900000,
    ),
    "goibert": dict(
        identifier="TwoheartsTechnologies/GoiBERT-M",
        revision="1e8e44bb764d24ccb0fc830bf9ce3134732286cf",
        preprocessing="raw_nfc",
        license="GoiBERT Community Model License 1.0; gated",
        estimated_encoder_parameters=49366016,
    ),
}
ROOT = Path("experiments/exp01b_sota")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fresh_directory(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError("Output must be new/empty. Successful runs are never overwritten.")
    path.mkdir(parents=True, exist_ok=True)
    return path
