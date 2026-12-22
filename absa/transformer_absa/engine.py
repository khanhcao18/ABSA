"""AdamW full fine-tuning with accumulation, Dev-only pair-F1 selection and safe resume."""

import csv
import json
import math
import os
import random
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, Subset
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from absa.core.evaluation import SENTIMENT_INDEX
from absa.models.svm import ASPECTS
from absa.paths import resolve_path
from experiment01.metrics import measure, select_threshold
from training.data import read_split, sha256
from training.models import choose_device, seed_everything
from transformer_absa.common import MODELS, fresh_directory, write_csv, write_json
from transformer_absa.data import dynamic_collate, encode, overlap_positions, validate_data_manifest
from transformer_absa.model import TransformerABSA
from transformer_absa.preprocessing import TextProcessor
from transformer_absa.runtime import hardware, memory, synchronize


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def save_atomic(value, path):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def resume_best_files(source, best_epoch):
    """Find the best paired with committed last.pt after an interrupted epoch save."""
    source = Path(source)
    for stem in ("best", "previous_best"):
        checkpoint = source / (stem + ".pt")
        if not checkpoint.exists():
            continue
        for metadata in (source / (stem + ".json"), source / "best.json"):
            try:
                epoch = json.loads(metadata.read_text())["epoch"]
            except (OSError, ValueError, KeyError):
                continue
            if epoch == best_epoch:
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                if saved["epoch"] == best_epoch:
                    return checkpoint, metadata, saved
                del saved
                break
    raise ValueError("Resume sibling best checkpoint does not match last checkpoint provenance")


def rng_state(generator, device):
    np_state = np.random.get_state()
    value = dict(
        python=random.getstate(),
        numpy=[np_state[0], np_state[1].tolist(), np_state[2], np_state[3], np_state[4]],
        torch=torch.get_rng_state(),
        loader=generator.get_state(),
    )
    if device.type == "mps":
        value["mps"] = torch.mps.get_rng_state()
    if device.type == "cuda":
        value["cuda"] = torch.cuda.get_rng_state_all()
    return value


def restore_rng(value, generator, device):
    random.setstate(value["python"])
    state = value["numpy"]
    np.random.set_state((state[0], np.asarray(state[1], dtype=np.uint32), *state[2:]))
    torch.set_rng_state(value["torch"])
    generator.set_state(value["loader"])
    if device.type == "mps" and "mps" in value:
        torch.mps.set_rng_state(value["mps"])
    if device.type == "cuda" and "cuda" in value:
        torch.cuda.set_rng_state_all(value["cuda"])


def development(model, loader, device, sentiment_weight, default_threshold=0.5):
    model.eval()
    total = aspect = sentiment = count = 0
    cats = []
    sents = []
    scores = []
    decisions = []
    with torch.inference_mode():
        for ids, mask, gc, gs in loader:
            output = model(ids.to(device), mask.to(device), gc.to(device), gs.to(device))
            n = len(ids)
            count += n
            a = float(output["aspect_loss"])
            s = float(output["sentiment_loss"])
            total += (a + sentiment_weight * s) * n
            aspect += a * n
            sentiment += s * n
            cats.append(gc.numpy())
            sents.append(gs.numpy())
            scores.append(output["aspect_logits"].sigmoid().cpu().numpy())
            decisions.append(output["sentiment_logits"].argmax(-1).cpu().numpy())
    gc = np.concatenate(cats)
    gs = np.concatenate(sents)
    score = np.concatenate(scores)
    raw = np.concatenate(decisions)
    best, curve = select_threshold(gc, gs, score, raw, default_threshold)
    metrics = measure(gc, gs, score >= best["threshold"], raw)
    metrics.pop("per_aspect")
    metrics["sc_gold_accuracy"] = (
        float((gs[gc.astype(bool)] == raw[gc.astype(bool)]).mean()) if gc.any() else 0.0
    )
    return dict(
        loss=total / count,
        aspect_loss=aspect / count,
        sentiment_loss=sentiment / count,
        threshold=best["threshold"],
        metrics=metrics,
        threshold_curve=curve,
    )


def validate_split_identity(config):
    if config.get("data_manifest"):
        return validate_data_manifest(config["train"], config["dev"], config["data_manifest"])
    reference = json.loads((Path(config["experiment_a"]) / "dataset_audit.json").read_text())
    for split in ("train", "dev"):
        if sha256(config[split]) != reference["split_hashes"][split]["sha256"]:
            raise ValueError(f"{split} does not match the frozen Experiment 1A split")
    return reference


def train(config):
    output = fresh_directory(config["output"])
    completed = []
    started = perf_counter()
    try:
        return _train(config, output, completed, started)
    except (Exception, KeyboardInterrupt) as exc:
        write_json(
            output / "status.json",
            dict(
                status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                error=f"{type(exc).__name__}: {exc}",
                completed_epochs=len(completed),
                test_evaluated=False,
                recovery=(
                    "Resume last.pt into a NEW output directory with the same schedule."
                    if (output / "last.pt").exists()
                    else "No completed epoch checkpoint yet. Restart in a NEW directory; existing logs are preserved."
                ),
            ),
        )
        raise


def _train(config, output, history, started):
    config.setdefault("precision", "fp32")
    config.setdefault("dynamic_padding", False)
    config.setdefault("num_workers", 0)
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError(
            "This trainer is single-GPU. DDP/torchrun is not implemented; selecting two GPUs does not distribute training."
        )
    identity = validate_split_identity(config)
    if config.get("data_manifest"):
        config.update(
            dataset_id=identity["dataset_id"],
            data_manifest_sha256=identity["data_manifest_sha256"],
        )
        shutil.copyfile(config["data_manifest"], output / "data_manifest.json")
    train_frame, dev_frame = read_split(config["train"]), read_split(config["dev"])
    device = choose_device(config["device"])
    amp_enabled = config["precision"] == "fp16"
    if amp_enabled and device.type != "cuda":
        raise ValueError("FP16 AMP requires CUDA; CPU/MPS keep the existing float32 path.")
    torch.set_num_threads(config["threads"])
    seed_everything(config["seed"], config["strict_determinism"] or device.type != "mps")
    if (
        MODELS[config["model_name"]]["estimated_encoder_parameters"] > 300_000_000
        and device.type != "cuda"
        and not config["allow_large_model"]
    ):
        raise ValueError(
            "CafeBERT full fine-tuning is not auto-approved for local RAM. Use CUDA or explicitly --allow-large-model after reviewing resources."
        )
    resume = (
        torch.load(config["resume"], map_location="cpu", weights_only=True)
        if config.get("resume")
        else None
    )
    if resume:
        if resume["epoch"] >= config["epochs"] or (
            config["patience"] > 0 and resume["bad_epochs"] >= config["patience"]
        ):
            raise ValueError(
                "Run already reached its schedule/early-stop limit; do not resume a completed experiment"
            )
        original = resume["config"]
        if original.get("data_manifest_sha256") != config.get("data_manifest_sha256"):
            raise ValueError("Resume data manifest changed; keep the same versioned dataset")
        keys = [
            "model_name",
            "pretrained_model",
            "revision",
            "epochs",
            "learning_rate",
            "batch_size",
            "gradient_accumulation_steps",
            "max_length",
            "weight_decay",
            "warmup_ratio",
            "sentiment_loss_weight",
            "dropout",
            "seed",
            "patience",
            "smoke",
            "train_limit",
            "dev_limit",
            "gradient_checkpointing",
        ]
        if any(original[k] != config[k] for k in keys):
            raise ValueError(
                "Resume requires identical training schedule/hyperparameters; only output/device/paths may change."
            )
        original_precision = (
            "fp16" if original.get("precision") in ("fp16", "cuda_fp16_amp") else "fp32"
        )
        if original_precision != config["precision"] or any(
            original.get(k, default) != config[k]
            for k, default in [("dynamic_padding", False), ("num_workers", 0)]
        ):
            raise ValueError(
                "Resume must preserve precision, padding and DataLoader settings; use a new experiment to change them."
            )
        for split in ("train", "dev"):
            if sha256(config[split]) != original["datasets"][split]["sha256"]:
                raise ValueError("Resume data changed")
        source = Path(config["resume"]).parent
        tokenizer = AutoTokenizer.from_pretrained(
            source / "tokenizer", local_files_only=True, trust_remote_code=False
        )
        model = TransformerABSA.from_saved_config(source / "encoder", config["dropout"])
        model.load_state_dict(resume["model_state_dict"], strict=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            config["pretrained_model"],
            revision=config["revision"],
            cache_dir=config["hf_cache"],
            trust_remote_code=False,
            use_fast=config["model_name"] != "phobert",
        )
        model = TransformerABSA.pretrained(
            config["pretrained_model"], config["revision"], config["dropout"], config["hf_cache"]
        )
    if config["max_length"] > model.encoder.config.max_position_embeddings - 2:
        raise ValueError("max-length exceeds the encoder positional limit")
    if config["model_name"] == "goibert" and config["max_length"] > 256:
        raise ValueError("GoiBERT positions above 256 were not trained; use max-length <=256")
    processor = TextProcessor(
        MODELS[config["model_name"]]["preprocessing"],
        config["text_cache"],
        config.get("vncorenlp_dir"),
    )
    train_data, train_text, train_keys = encode(
        train_frame, tokenizer, processor, config["max_length"]
    )
    dev_data, dev_text, dev_keys = encode(dev_frame, tokenizer, processor, config["max_length"])
    overlap = overlap_positions(train_text, dev_text, train_keys, dev_keys)
    if overlap:
        write_json(output / "train_dev_overlap.json", dict(dev_row_positions=overlap))
        raise ValueError(
            "Additional Train/Dev duplicates under new preprocessing/tokenization. No data dropped; resolve a versioned protocol before training."
        )
    if config["smoke"]:
        train_data = Subset(train_data, range(min(config["train_limit"], len(train_data))))
        dev_data = Subset(dev_data, range(min(config["dev_limit"], len(dev_data))))
    if config["gradient_checkpointing"]:
        model.encoder.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    config.update(
        actual_device=str(device),
        precision="cuda_fp16_amp" if amp_enabled else "float32",
        evaluation_precision="float32",
        evaluation_padding="fixed_max_length; matches standalone predictor",
        parameter_precision="float32",
        dataloader_state_version=resume["config"].get("dataloader_state_version", 1)
        if resume
        else 2,
        training_mode="full_encoder_fine_tuning",
        pooling="attention-mask mean over non-padding tokens including special tokens",
        aspect_order=list(ASPECTS),
        sentiment_mapping=SENTIMENT_INDEX,
        absent=-1,
        preprocessing=processor.spec,
        preprocessing_signature=processor.signature,
        datasets={
            s: dict(path=str(resolve_path(config[s])), sha256=sha256(config[s]))
            for s in ("train", "dev")
        },
        actual_train_samples=len(train_data),
        actual_dev_samples=len(dev_data),
        effective_batch_size=config["batch_size"] * config["gradient_accumulation_steps"],
        total_parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        hardware=hardware(device),
        selection_metric="Dev threshold-optimized pair_micro_f1",
        loss_definition="ACD BCE mean over batch*10; SC CE mean over gold-present positions; total ACD + weight*SC. Accumulation averages actual microbatches (including final partial group).",
        experiment_a_protocol_sha256=sha256(Path(config["experiment_a"]) / "protocol.json"),
        experiment_a_clean_manifest_sha256=sha256(Path(config["experiment_a"]) / "sample_ids.json"),
        optimizer_config=dict(
            name="AdamW",
            betas=[0.9, 0.999],
            eps=1e-8,
            foreach=False,
            weight_decay=config["weight_decay"],
        ),
        scheduler_config=dict(
            name="linear_warmup_decay",
            warmup_ratio=config["warmup_ratio"],
            total_updates=math.ceil(
                math.ceil(len(train_data) / config["batch_size"])
                / config["gradient_accumulation_steps"]
            )
            * config["epochs"],
        ),
        source_hashes={
            str(p): sha256(p)
            for p in [
                *Path("absa/transformer_absa").glob("*.py"),
                Path("absa/cli/train_transformer.py"),
                Path("absa/experiment01/metrics.py"),
            ]
        },
    )
    tokenizer.save_pretrained(output / "tokenizer")
    model.encoder.config.save_pretrained(output / "encoder")
    config["tokenizer_hashes"] = {
        p.name: sha256(p) for p in (output / "tokenizer").iterdir() if p.is_file()
    }
    write_json(output / "config.json", config)
    generator = torch.Generator().manual_seed(config["seed"])
    loader_options = dict(num_workers=config["num_workers"], pin_memory=device.type == "cuda")
    if config["dynamic_padding"]:
        loader_options["collate_fn"] = dynamic_collate
    if config["num_workers"]:
        loader_options.update(persistent_workers=True, multiprocessing_context="spawn")
    # Separate sampling RNG from worker/iterator seeding for epoch-boundary resume.
    worker_generator = torch.Generator().manual_seed(config["seed"] + 1)
    legacy_loader = bool(resume and resume["config"].get("dataloader_state_version", 1) == 1)
    train_loader = DataLoader(
        train_data,
        batch_size=config["batch_size"],
        sampler=RandomSampler(train_data, generator=generator),
        generator=generator if legacy_loader else worker_generator,
        **loader_options,
    )
    # Match standalone prediction shapes so Dev threshold boundary scores replay
    # on the same backend; dynamic padding is a training-only memory optimization.
    dev_options = {key: value for key, value in loader_options.items() if key != "collate_fn"}
    dev_loader = DataLoader(dev_data, batch_size=config["batch_size"], shuffle=False, **dev_options)
    accumulation = config["gradient_accumulation_steps"]
    steps_per_epoch = math.ceil(len(train_loader) / accumulation)
    total_steps = steps_per_epoch * config["epochs"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
        foreach=False,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, math.ceil(total_steps * config["warmup_ratio"]), total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    best_score = -1.0
    best_epoch = 0
    bad_epochs = 0
    first_epoch = 1
    updates = 0
    if resume:
        optimizer.load_state_dict(resume["optimizer_state_dict"])
        scheduler.load_state_dict(resume["scheduler_state_dict"])
        if amp_enabled:
            if "scaler_state_dict" not in resume:
                raise ValueError("FP16 resume checkpoint lacks GradScaler state")
            scaler.load_state_dict(resume["scaler_state_dict"])
        restore_rng(resume["rng_state"], generator, device)
        first_epoch = resume["epoch"] + 1
        best_score = resume["best_score"]
        best_epoch = resume["best_epoch"]
        bad_epochs = resume["bad_epochs"]
        updates = resume["optimizer_updates"]
        history.extend(resume["history"])
        best_file, best_metadata, previous_best = resume_best_files(source, best_epoch)
        if previous_best["epoch"] != best_epoch:
            raise ValueError(
                "Resume sibling best checkpoint does not match last checkpoint provenance"
            )
        shutil.copy2(best_file, output / "best.pt")
        shutil.copy2(best_metadata, output / "best.json")
        shutil.copy2(config["resume"], output / "last.pt")
        del previous_best, resume
    sample_parameter = next(p for n, p in model.encoder.named_parameters() if "query.weight" in n)
    before = sample_parameter.detach().flatten()[:512].cpu().clone()
    smoke_evidence = {}
    batch_fields = [
        "epoch",
        "batch",
        "loss",
        "aspect_loss",
        "sentiment_loss",
        "learning_rate",
        "optimizer_updates",
        "amp_scale",
        "amp_skipped_updates",
    ]
    skipped_updates = 0
    with (output / "batches.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=batch_fields)
        writer.writeheader()
        for epoch in range(first_epoch, config["epochs"] + 1):
            if bad_epochs >= config["patience"] and config["patience"] > 0:
                break
            epoch_start = perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            losses = acd = sc = seen = 0.0
            progress = tqdm(
                train_loader,
                desc=f"{config['model_name']} epoch {epoch}/{config['epochs']}",
                disable=config["quiet"],
            )
            for index, (ids, mask, gc, gs) in enumerate(progress):
                with torch.autocast(
                    device_type=device.type, dtype=torch.float16, enabled=amp_enabled
                ):
                    out = model(
                        ids.to(device, non_blocking=True),
                        mask.to(device, non_blocking=True),
                        gc.to(device, non_blocking=True),
                        gs.to(device, non_blocking=True),
                    )
                    loss = (
                        out["aspect_loss"] + config["sentiment_loss_weight"] * out["sentiment_loss"]
                    )
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                group_start = (index // accumulation) * accumulation
                actual_group_size = min(accumulation, len(train_loader) - group_start)
                scaler.scale(loss / actual_group_size).backward()
                if (index + 1) % accumulation == 0 or index + 1 == len(train_loader):
                    scaler.unscale_(optimizer)
                    grad = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), config["clip_norm"], error_if_nonfinite=not amp_enabled
                    )
                    if not smoke_evidence and torch.isfinite(grad):
                        smoke_evidence = dict(
                            acd_shape=list(out["aspect_logits"].shape),
                            sc_shape=list(out["sentiment_logits"].shape),
                            global_gradient_norm=float(grad),
                            encoder_probe_gradient_norm=float(sample_parameter.grad.norm()),
                            losses_finite=True,
                            pretrained_encoder_loaded=True,
                        )
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= old_scale:
                        scheduler.step()
                        updates += 1
                    else:
                        skipped_updates += 1
                    optimizer.zero_grad(set_to_none=True)
                n = len(ids)
                seen += n
                losses += float(loss.detach()) * n
                acd += float(out["aspect_loss"].detach()) * n
                sc += float(out["sentiment_loss"].detach()) * n
                writer.writerow(
                    dict(
                        epoch=epoch,
                        batch=index + 1,
                        loss=float(loss.detach()),
                        aspect_loss=float(out["aspect_loss"].detach()),
                        sentiment_loss=float(out["sentiment_loss"].detach()),
                        learning_rate=optimizer.param_groups[0]["lr"],
                        optimizer_updates=updates,
                        amp_scale=scaler.get_scale(),
                        amp_skipped_updates=skipped_updates,
                    )
                )
                progress.set_postfix(
                    refresh=False,
                    loss=f"{float(loss.detach()):.4f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.2g}",
                    updates=updates,
                )
            stream.flush()
            validated = development(model, dev_loader, device, config["sentiment_loss_weight"])
            synchronize(device)
            score = validated["metrics"]["pair_micro_f1"]
            row = dict(
                epoch=epoch,
                train_loss=losses / seen,
                train_acd_loss=acd / seen,
                train_sc_loss=sc / seen,
                val_loss=validated["loss"],
                val_acd_loss=validated["aspect_loss"],
                val_sc_loss=validated["sentiment_loss"],
                val_pair_micro_f1=score,
                val_acd_micro_f1=validated["metrics"]["acd_micro_f1"],
                val_acd_macro_f1=validated["metrics"]["acd_macro_f1"],
                val_sc_gold_macro_f1=validated["metrics"]["sc_gold_macro_f1"],
                threshold=validated["threshold"],
                learning_rate=optimizer.param_groups[0]["lr"],
                epoch_seconds=perf_counter() - epoch_start,
                optimizer_updates=updates,
            )
            history.append(row)
            improved = score > best_score
            if improved:
                best_score = score
                best_epoch = epoch
                bad_epochs = 0
            else:
                bad_epochs += 1
            checkpoint = dict(
                schema_version=1,
                epoch=epoch,
                config=config,
                model_state_dict=cpu_tree(model.state_dict()),
                dev_metrics=validated["metrics"],
                threshold=validated["threshold"],
                best_score=best_score,
                best_epoch=best_epoch,
                bad_epochs=bad_epochs,
                optimizer_updates=updates,
                history=history.copy(),
            )
            if improved:
                if config.get("preserve_resume_pair") and (output / "best.pt").exists():
                    (output / "best.pt").replace(output / "previous_best.pt")
                    (output / "best.json").replace(output / "previous_best.json")
                save_atomic(checkpoint, output / "best.pt")
                write_json(
                    output / "best.json",
                    dict(epoch=epoch, dev_pair_micro_f1=score, threshold=validated["threshold"]),
                )
            last = dict(
                **checkpoint,
                optimizer_state_dict=cpu_tree(optimizer.state_dict()),
                scheduler_state_dict=scheduler.state_dict(),
                rng_state=rng_state(generator, device),
                scaler_state_dict=scaler.state_dict(),
            )
            save_atomic(last, output / "last.pt")
            if config.get("preserve_resume_pair"):
                for name in ("previous_best.pt", "previous_best.json"):
                    (output / name).unlink(missing_ok=True)
            write_json(output / "history.json", history)
            write_csv(output / "history.csv", history)
            write_json(
                output / "dev_thresholds" / f"epoch_{epoch:04d}.json", validated["threshold_curve"]
            )
            print(
                f"Epoch {epoch}: train={row['train_loss']:.5f} Dev loss={row['val_loss']:.5f} ACD micro F1={row['val_acd_micro_f1'] * 100:.2f}% SC gold F1={row['val_sc_gold_macro_f1'] * 100:.2f}% PAIR micro F1={score * 100:.2f}% threshold={row['threshold']:.6f} duration={row['epoch_seconds']:.2f}s best_epoch={best_epoch}",
                flush=True,
            )
            del last, checkpoint
    smoke_evidence["encoder_probe_weight_max_change"] = float(
        (sample_parameter.detach().flatten()[:512].cpu() - before).abs().max()
    )
    smoke_evidence["nonzero_encoder_gradients"] = (
        smoke_evidence.get("encoder_probe_gradient_norm", 0) > 0
    )
    smoke_evidence["encoder_optimizer_updated"] = (
        smoke_evidence["encoder_probe_weight_max_change"] > 0
    )
    write_json(output / "training_verification.json", smoke_evidence)
    write_json(
        output / "status.json",
        dict(
            status="complete",
            completed_epochs=len(history),
            best_epoch=best_epoch,
            early_stopped=len(history) < config["epochs"],
            smoke=config["smoke"],
            test_evaluated=False,
            training_seconds=perf_counter() - started,
            optimizer_updates=updates,
            resources=memory(device),
            checkpoint_bytes={n: (output / n).stat().st_size for n in ("best.pt", "last.pt")},
        ),
    )
    return history
