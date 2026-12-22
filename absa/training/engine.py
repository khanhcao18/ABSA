"""Adam training, development-only model selection, real logs and self-contained checkpoints."""

import csv
import json
import math
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from absa.core.evaluation import SENTIMENT_INDEX, scores
from absa.models.padding import MASKED_PADDING
from absa.models.svm import ASPECTS
from absa.paths import resolve_path
from training.config import DEFAULT_PATIENCE, DEFAULT_WEIGHT_DECAY, training_profile
from training.data import encode_frame, ensure_disjoint, read_split, sha256, transform_for
from training.models import (
    choose_device,
    forward,
    initialize_embeddings,
    make_model,
    seed_everything,
)

METRICS = [
    "acd_flat_macro_f1",
    "acd_per_aspect_positive_macro_f1",
    "sc_flat_macro_with_absence_f1",
    "sc_gold_aspects_macro_f1",
    "sc_end_to_end_three_polarities_macro_f1",
]


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def canonical_arrays(output, labels, module):
    n = labels.shape[0]
    cats, sents, gold_cats, gold_sents = [np.full((n, 10), -1, dtype=int) for _ in range(4)]
    labels = labels.detach().cpu().numpy()
    detected = output["pred_category"].detach().cpu().numpy()
    predicted = output["pred_sentiment"].detach().cpu().numpy()
    for j, aspect in enumerate(ASPECTS):
        k = module.aspect2idx[aspect]
        cats[:, j] = detected[:, k]
        gold_cats[:, j] = labels[:, k].astype(int)
        for label, raw in module.sentiment2idx.items():
            sents[predicted[:, k] == raw, j] = SENTIMENT_INDEX[label]
            gold_sents[labels[:, k + 10] == raw, j] = SENTIMENT_INDEX[label]
    return cats, sents, gold_cats, gold_sents


def run_pass(
    model, module, key, loader, device, config, optimizer=None, epoch=0, batch_writer=None
):
    training = optimizer is not None
    model.train(training)
    totals = {k: 0.0 for k in ("loss", "acd_loss", "sc_loss")}
    n = 0
    collected = [[] for _ in range(4)]
    started = perf_counter()
    progress = tqdm(
        loader,
        desc=f"Epoch {epoch}/{config['epochs']} {'train' if training else 'dev'}",
        disable=config.get("quiet", False),
        leave=False,
    )
    with torch.set_grad_enabled(training):
        for batch_index, (ids, mask, labels) in enumerate(progress, 1):
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            if optimizer:
                optimizer.zero_grad(set_to_none=True)
            output = forward(model, key, ids, mask, labels, config["threshold"])
            loss = output["acd_loss"] + config["sentiment_weight"] * output["sc_loss"]
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss: training stopped without claiming a result.")
            if optimizer:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config["clip_norm"], error_if_nonfinite=True
                )
                optimizer.step()
            values = dict(
                loss=float(loss.detach().cpu()),
                acd_loss=float(output["acd_loss"].detach().cpu()),
                sc_loss=float(output["sc_loss"].detach().cpu()),
            )
            count = len(ids)
            n += count
            for k, v in values.items():
                totals[k] += v * count
            progress.set_postfix(
                loss=f"{values['loss']:.4f}",
                ACD=f"{values['acd_loss']:.4f}",
                SC=f"{values['sc_loss']:.4f}",
            )
            if batch_writer:
                batch_writer.writerow(
                    dict(
                        epoch=epoch,
                        phase="train" if training else "dev",
                        batch=batch_index,
                        samples=count,
                        **values,
                        elapsed_seconds=perf_counter() - started,
                    )
                )
            if not training:
                for array, values_array in zip(
                    collected, canonical_arrays(output, labels, module), strict=True
                ):
                    array.append(values_array)
    synchronize(device)
    result = {k: v / n for k, v in totals.items()}
    result["seconds"] = perf_counter() - started
    if not training:
        pred_cats, pred_sents, gold_cats, gold_sents = [np.concatenate(a) for a in collected]
        result.update(scores(gold_cats, gold_sents, pred_cats, pred_sents))
        result["prediction_diagnostics"] = dict(
            unique_aspect_sets=int(np.unique(pred_cats, axis=0).shape[0]),
            detected_per_aspect={
                aspect: int(pred_cats[:, i].sum()) for i, aspect in enumerate(ASPECTS)
            },
            samples=int(len(pred_cats)),
        )
    return result


def train_neural(config, tokenizer):
    config.setdefault("patience", DEFAULT_PATIENCE)
    if not isinstance(config["patience"], int) or config["patience"] < 0:
        raise ValueError("Patience must be a nonnegative integer; 0 disables early stopping.")
    config.setdefault("weight_decay", DEFAULT_WEIGHT_DECAY)
    config["training_profile"] = training_profile(config["weight_decay"])
    config.setdefault("padding_semantics", MASKED_PADDING)
    config.setdefault("pad_token_id", tokenizer.pad_token_id)
    if config["pad_token_id"] != tokenizer.pad_token_id:
        raise ValueError("Configured padding ID differs from the training tokenizer.")
    output = Path(config["output"])
    if output.exists() and any(output.iterdir()):
        raise ValueError(
            "Run output must be new/empty; existing checkpoints are never overwritten."
        )
    train_frame, dev_frame = read_split(config["train"]), read_split(config["dev"])
    if config.get("smoke") and (
        len(train_frame) > 400 or len(dev_frame) > 64 or config["epochs"] > 3
    ):
        raise ValueError("Smoke runs are bounded to 400 Train / 64 Dev reviews and three epochs.")
    ensure_disjoint(train_frame, dev_frame, transform_for(config["model"]))
    seed_everything(config["seed"], config["deterministic"])
    torch.set_num_threads(config["threads"])
    model, module = make_model(config)
    config["initialization"] = initialize_embeddings(model, config, config.get("embedding_matrix"))
    train_data = encode_frame(train_frame, module, tokenizer, config["model"], config["max_tokens"])
    dev_data = encode_frame(dev_frame, module, tokenizer, config["model"], config["max_tokens"])
    embedding = model.embed if config["model"] == "LSTM + Attention" else model.word_embedder
    if (
        int(train_data.tensors[0].max()) >= embedding.num_embeddings
        or int(dev_data.tensors[0].max()) >= embedding.num_embeddings
    ):
        raise ValueError("Tokenizer IDs exceed the configured embedding rows.")
    device = choose_device(config["device"])
    model.to(device)
    # Probe backward before any optimizer update; auto MPS can explicitly fall back to CPU.
    probe = [t[: min(2, len(train_data))].to(device) for t in train_data.tensors]
    try:
        out = forward(model, config["model"], *probe, config["threshold"])
        (out["acd_loss"] + config["sentiment_weight"] * out["sc_loss"]).backward()
        model.zero_grad(set_to_none=True)
    except (RuntimeError, NotImplementedError) as exc:
        if device.type != "mps" or config["device"] != "auto":
            raise RuntimeError(
                f"Device probe failed on {device}; use --device cpu if unsupported: {exc}"
            ) from exc
        print(f"MPS probe unsupported; explicitly falling back to CPU: {exc}", flush=True)
        config["device_fallback"] = str(exc)
        device = torch.device("cpu")
        model.to(device).zero_grad(set_to_none=True)
    seed_everything(config["seed"], config["deterministic"])
    config.update(
        actual_device=str(device),
        train_samples=len(train_data),
        dev_samples=len(dev_data),
        datasets={
            name: {"path": str(resolve_path(config[name])), "sha256": sha256(config[name])}
            for name in ("train", "dev")
        },
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        package_versions={
            name: version(name)
            for name in ("transformers", "scikit-learn", "pyvi", "pandas", "tqdm")
        },
        parameter_count=sum(p.numel() for p in model.parameters()),
        optimizer_config=dict(
            name="Adam",
            learning_rate=config["learning_rate"],
            weight_decay=config["weight_decay"],
            weight_decay_semantics="L2 penalty on all trainable parameters; default disabled",
        ),
        initial_parameter_norms=dict(
            embedding=float(embedding.weight.detach().norm().cpu()),
            lstm_input=float(model.lstm.weight_ih_l0.detach().norm().cpu()),
        ),
        effective_dropout={
            n: m.p for n, m in model.named_modules() if isinstance(m, torch.nn.Dropout)
        },
        source_hashes={
            str(p): sha256(p)
            for p in [
                Path(module.__file__),
                Path("absa/models/utils.py"),
                Path("absa/models/padding.py"),
                Path("absa/core/preprocessing.py"),
                Path(__file__),
                Path(__file__).with_name("models.py"),
                Path(__file__).with_name("data.py"),
                Path(__file__).with_name("config.py"),
            ]
        },
        label_mapping={"aspects": module.aspect2idx, "sentiments": module.sentiment2idx},
        loss_definition="Sum of per-aspect mean BCEWithLogits + sentiment_weight * sum of per-aspect CE over present gold aspects; epoch losses are batch losses weighted by batch sample count.",
    )
    output.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(output / "tokenizer")
    config["tokenizer_hashes"] = {
        p.name: sha256(p) for p in sorted((output / "tokenizer").iterdir()) if p.is_file()
    }
    write_json(output / "config.json", config)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    generator = torch.Generator().manual_seed(config["seed"])
    train_loader = DataLoader(
        train_data,
        batch_size=config["batch_size"],
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    dev_loader = DataLoader(dev_data, batch_size=config["batch_size"], shuffle=False, num_workers=0)
    history, best = [], -math.inf
    bad_epochs, early_stopped = 0, False
    batch_fields = [
        "epoch",
        "phase",
        "batch",
        "samples",
        "loss",
        "acd_loss",
        "sc_loss",
        "elapsed_seconds",
    ]
    fields = [
        "epoch",
        "train_loss",
        "train_acd_loss",
        "train_sc_loss",
        "val_loss",
        "val_acd_loss",
        "val_sc_loss",
        "val_acd_f1",
        "val_sc_f1",
        "selection_value",
        "epoch_seconds",
        "train_seconds",
        "dev_seconds",
    ]
    print(
        f"Training {config['model']} on {device}; initialization={config['initialization']['kind']}; Test is not loaded.",
        flush=True,
    )
    try:
        with (
            (output / "history.csv").open("w", newline="") as file,
            (output / "batches.csv").open("w", newline="") as batches,
        ):
            writer, batch_writer = (
                csv.DictWriter(file, fieldnames=fields),
                csv.DictWriter(batches, fieldnames=batch_fields),
            )
            writer.writeheader()
            batch_writer.writeheader()
            for epoch in range(1, config["epochs"] + 1):
                started = perf_counter()
                trained = run_pass(
                    model,
                    module,
                    config["model"],
                    train_loader,
                    device,
                    config,
                    optimizer,
                    epoch,
                    batch_writer,
                )
                validated = run_pass(
                    model,
                    module,
                    config["model"],
                    dev_loader,
                    device,
                    config,
                    None,
                    epoch,
                    batch_writer,
                )
                selection = validated[config["selection_metric"]]
                embedding_norm = float(embedding.weight.detach().norm().cpu())
                lstm_input_norm = float(model.lstm.weight_ih_l0.detach().norm().cpu())
                initial_norm = config["initial_parameter_norms"]["embedding"]
                embedding_ratio = embedding_norm / initial_norm if initial_norm > 0 else None
                health = dict(
                    **validated["prediction_diagnostics"],
                    embedding_norm=embedding_norm,
                    embedding_norm_ratio=embedding_ratio,
                    lstm_input_norm=lstm_input_norm,
                )
                row = dict(
                    epoch=epoch,
                    train_loss=trained["loss"],
                    train_acd_loss=trained["acd_loss"],
                    train_sc_loss=trained["sc_loss"],
                    val_loss=validated["loss"],
                    val_acd_loss=validated["acd_loss"],
                    val_sc_loss=validated["sc_loss"],
                    val_acd_f1=validated["acd_per_aspect_positive_macro_f1"],
                    val_sc_f1=validated["sc_end_to_end_three_polarities_macro_f1"],
                    selection_value=selection,
                    epoch_seconds=perf_counter() - started,
                    train_seconds=trained["seconds"],
                    dev_seconds=validated["seconds"],
                )
                history.append(
                    dict(
                        **row,
                        dev_metrics={k: validated[k] for k in METRICS},
                        learning_diagnostics=health,
                    )
                )
                writer.writerow(row)
                file.flush()
                batches.flush()
                write_json(output / "history.json", history)
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                checkpoint = dict(
                    schema_version=1,
                    epoch=epoch,
                    model_state_dict=state,
                    config=config,
                    dev_metrics=validated,
                    selection_metric=config["selection_metric"],
                    selection_value=selection,
                )
                if selection > best:
                    best = selection
                    bad_epochs = 0
                    torch.save(checkpoint, output / "best.pt")
                    write_json(
                        output / "best.json",
                        dict(
                            epoch=epoch,
                            selection_metric=config["selection_metric"],
                            selection_value=selection,
                        ),
                    )
                else:
                    bad_epochs += 1
                torch.save(
                    dict(**checkpoint, optimizer_state_dict=optimizer.state_dict()),
                    output / "last.pt",
                )
                if config.get("save_every", 0) and epoch % config["save_every"] == 0:
                    torch.save(checkpoint, output / f"epoch_{epoch:04d}.pt")
                print(
                    f"Epoch {epoch}/{config['epochs']} train_loss={row['train_loss']:.5f} val_loss={row['val_loss']:.5f} "
                    f"val_ACD_F1={row['val_acd_f1']:.3f}% val_SC_F1={row['val_sc_f1']:.3f}% "
                    f"seconds={row['epoch_seconds']:.2f} best_{config['selection_metric']}={best:.3f}%",
                    flush=True,
                )
                print(
                    f"Learning check: {health['unique_aspect_sets']} distinct Dev aspect sets; "
                    f"embedding norm={embedding_norm:.4f}; lstm input norm={lstm_input_norm:.4f}.",
                    flush=True,
                )
                if embedding_ratio is not None and embedding_ratio < 0.01:
                    print(
                        "Warning: embedding norm is below 1% of initialization. "
                        "Check the optimizer/L2 setting before continuing a long run.",
                        flush=True,
                    )
                if config["patience"] > 0 and bad_epochs >= config["patience"]:
                    early_stopped = True
                    print(
                        f"Early stopping at epoch {epoch}: Dev {config['selection_metric']} "
                        f"did not improve for {bad_epochs} consecutive epochs. "
                        f"Best={best:.3f}%; selected checkpoint: {output / 'best.pt'}.",
                        flush=True,
                    )
                    break
        write_json(
            output / "status.json",
            dict(
                status="complete",
                epochs=len(history),
                requested_epochs=config["epochs"],
                early_stopped=early_stopped,
                selection_metric=config["selection_metric"],
                patience=config["patience"],
                test_evaluated=False,
            ),
        )
    except Exception as exc:
        write_json(
            output / "status.json",
            dict(status="failed", error=str(exc), epochs=len(history), test_evaluated=False),
        )
        raise
    return history
