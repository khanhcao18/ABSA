"""Shared prediction schema, frozen-protocol checks and measured inference timing."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from absa.core.evaluation import SENTIMENT_INDEX
from absa.models.svm import ASPECTS
from training.data import read_split, sha256
from transformer_absa.common import write_json
from transformer_absa.data import input_keys, overlap_positions
from transformer_absa.runtime import synchronize


def load_protocol(path=None):
    path = (
        Path(path)
        if path
        else Path(
            json.loads(Path("experiments/exp01b_sota/protocols/latest.json").read_text())[
                "manifest"
            ]
        )
    )
    protocol = json.loads(path.read_text())
    if protocol["status"] != "verified_for_listed_encoders":
        raise ValueError("Dataset protocol is blocked by Train/Dev overlap")
    return path, protocol


def frozen_frame(path, protocol):
    parent = Path(protocol["experiment_a"])
    if sha256(parent / "sample_ids.json") != protocol["parent_manifest_sha256"]:
        raise ValueError("Parent frozen IDs changed")
    if sha256(parent / "clean_test.csv") != protocol["source_clean_test_sha256"]:
        raise ValueError("Parent frozen Test changed")
    frame = read_split(Path(path).parent / "clean_test.csv")
    parent_frame = read_split(parent / "clean_test.csv")
    expected = parent_frame.iloc[protocol["retained_parent_positions"]].reset_index(drop=True)
    if not frame.equals(expected) or len(frame) != len(protocol["retained_ids"]):
        raise ValueError("Common Test text or labels differ from the frozen parent IDs")
    original = [r for r in json.loads((parent / "sample_ids.json").read_text()) if r["retained"]]
    records = [original[i] for i in protocol["retained_parent_positions"]]
    if [r["sample_id"] for r in records] != protocol["retained_ids"]:
        raise ValueError("Common sample ID order changed")
    return frame, protocol["retained_ids"], [r["source_row_position"] for r in records]


def validate_predictor_protocol(predictor, protocol):
    audit = protocol["models"].get(predictor.name)
    if audit is None:
        raise ValueError(
            "Encoder was not successfully audited in this common protocol. Run audit_transformer_data.py first."
        )
    for name, actual in [
        ("identifier", predictor.config["pretrained_model"]),
        ("revision", predictor.config["revision"]),
        ("max_length", predictor.config["max_length"]),
        ("preprocessing_signature", predictor.config["preprocessing_signature"]),
    ]:
        if audit[name] != actual:
            raise ValueError(
                f"Protocol mismatch: {name}; audit this configuration before evaluating Test"
            )


def audit_training_test_overlap(predictor, reference_paths, test_frame):
    """Certify new training inputs against frozen Test before scoring a new dataset version."""
    reference_texts, reference_keys = [], []
    identities = {}
    for split, path in reference_paths.items():
        digest = sha256(path)
        if digest != predictor.config["datasets"][split]["sha256"]:
            raise ValueError("Training/reference split hash changed")
        frame = read_split(path)
        texts = list(frame.comment)
        reference_texts.extend(predictor.processor.process(texts))
        reference_keys.extend(input_keys(predictor.inputs(texts)))
        identities[split] = dict(sha256=digest, rows=len(frame))
    texts = list(test_frame.comment)
    overlaps = overlap_positions(
        reference_texts,
        predictor.processor.process(texts),
        reference_keys,
        input_keys(predictor.inputs(texts)),
    )
    return dict(
        dataset_id=predictor.config["dataset_id"],
        data_manifest_sha256=predictor.config["data_manifest_sha256"],
        training_split_hashes=identities,
        preprocessing_signature=predictor.config["preprocessing_signature"],
        max_length=predictor.config["max_length"],
        test_overlap_positions=overlaps,
        status="blocked_train_test_overlap" if overlaps else "verified_reference_inputs",
    )


def write_predictions(
    path,
    frame,
    ids,
    positions,
    gc,
    gs,
    detected,
    prediction,
    aspect_kind="uncalibrated_sigmoid",
    sentiment_kind="uncalibrated_softmax",
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = prediction["raw_sentiments"]
    labels = list(SENTIMENT_INDEX)

    def entries(cats, sents):
        return [
            dict(
                aspect=ASPECTS[j],
                sentiment=labels[int(sents[j])] if sents[j] >= 0 else "UNRESOLVED",
            )
            for j in range(10)
            if cats[j]
        ]

    with path.open("w") as file:
        for i, identifier in enumerate(ids):
            item = dict(
                sample_id=identifier,
                source_row_position=int(positions[i]),
                comment=str(frame.comment.iloc[i]),
                gold_labels=entries(gc[i], gs[i]),
                predicted_labels=entries(detected[i], raw[i]),
                gold_aspects=gc[i].tolist(),
                gold_sentiments=gs[i].tolist(),
                predicted_aspects=detected[i].tolist(),
                sentiment_head_predictions=raw[i].tolist(),
                predicted_sentiments=np.where(detected[i], raw[i], -1).tolist(),
                aspect_scores=prediction["aspect_scores"][i].tolist(),
                aspect_score_kind=aspect_kind,
                sentiment_scores=None
                if prediction["sentiment_scores"] is None
                else prediction["sentiment_scores"][i].tolist(),
                sentiment_score_kind=sentiment_kind,
                raw_aspect_logits=prediction["aspect_logits"][i].tolist()
                if prediction.get("aspect_logits") is not None
                else None,
                raw_sentiment_logits=prediction["sentiment_logits"][i].tolist()
                if prediction.get("sentiment_logits") is not None
                else None,
            )
            file.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")


def save_confusions(path, gc, gs, detected, raw):
    labels = ["Positive", "Negative", "Neutral", "Absent", "Unresolved"]
    gold = np.where(gc, gs, 3)
    pred = np.where(detected, np.where(raw < 0, 4, raw), 3)
    write_json(
        path,
        dict(
            labels=labels,
            end_to_end=confusion_matrix(gold.ravel(), pred.ravel(), labels=range(5)).tolist(),
            gold_aspect_sc=confusion_matrix(
                gs[gc.astype(bool)],
                np.where(raw[gc.astype(bool)] < 0, 4, raw[gc.astype(bool)]),
                labels=range(5),
            ).tolist(),
        ),
    )


def timing_summary(records):
    seconds = np.asarray([r["seconds"] for r in records])
    samples = sum(r["samples"] for r in records)
    return dict(
        batch_median_ms=float(np.median(seconds) * 1000),
        batch_p95_ms=float(np.percentile(seconds, 95) * 1000),
        amortized_ms_per_review=float(seconds.sum() / samples * 1000),
        throughput_reviews_per_second=float(samples / seconds.sum()),
        timed_batches=len(records),
        note="Median/p95 are batch latencies, not per-review latency percentiles; amortized ms/review includes final partial batches.",
    )


def benchmark(
    predictor, texts, batch_size, repeats, device, prepare, encoded_forward, transformer=False
):
    def call(block):
        return (
            predictor.predict(block, batch_size, use_cache=False)
            if transformer
            else predictor.predict(block, batch_size)
        )

    call(texts[:batch_size])
    synchronize(device)
    e2e = []
    first = []
    for repeat in range(repeats):
        for start in range(0, len(texts), batch_size):
            block = texts[start : start + batch_size]
            synchronize(device)
            clock = perf_counter()
            pred = call(block)
            synchronize(device)
            e2e.append(
                dict(
                    repeat=repeat + 1,
                    start=start,
                    samples=len(block),
                    seconds=perf_counter() - clock,
                )
            )
            if repeat == 0:
                first.append(pred)
    predicted = dict(
        aspect_scores=np.concatenate([p["aspect_scores"] for p in first]),
        raw_sentiments=np.concatenate([p["raw_sentiments"] for p in first]),
        sentiment_scores=np.concatenate([p["sentiment_scores"] for p in first])
        if first[0]["sentiment_scores"] is not None
        else None,
    )
    for key in ("aspect_logits", "sentiment_logits"):
        if first[0].get(key) is not None:
            predicted[key] = np.concatenate([p[key] for p in first])
    encoded = prepare(texts)

    def block_at(start, end):
        return (
            {k: v[start:end] for k, v in encoded.items()}
            if isinstance(encoded, dict)
            else encoded[start:end]
        )

    with torch.inference_mode():
        encoded_forward(block_at(0, batch_size))
        synchronize(device)
        model_only = []
        for repeat in range(repeats):
            for start in range(0, len(texts), batch_size):
                block = block_at(start, start + batch_size)
                synchronize(device)
                clock = perf_counter()
                result = encoded_forward(block)
                synchronize(device)
                model_only.append(
                    dict(
                        repeat=repeat + 1,
                        start=start,
                        samples=min(batch_size, len(texts) - start),
                        seconds=perf_counter() - clock,
                    )
                )
                del result
    return predicted, dict(
        end_to_end=timing_summary(e2e),
        encoded_model_forward=timing_summary(model_only),
        records=dict(end_to_end=e2e, encoded_model_forward=model_only),
        scopes=dict(
            end_to_end="Fresh preprocessing (including real segmentation), tokenization/vectorization, forward, score conversion and device transfers; no disk/model loading/metrics.",
            encoded_model_forward="Prepared device-resident input forward only; no text processing, tokenization, input transfer or external score conversion. Existing recurrent forward internally formats scores.",
            warmup="One batch for each scope; same batch size, sample order, repeats; sequential, no mixed precision.",
        ),
    )
