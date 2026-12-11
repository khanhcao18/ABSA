"""A few real default-width optimizer steps for cost estimation, never a full training run."""

import argparse
import gc
import json
import math
import platform
from pathlib import Path
from time import perf_counter

import torch

from absa.core.inference import NEURAL_MODELS, get_tokenizer
from training.data import encode_frame, read_split
from training.engine import synchronize, write_json
from training.models import choose_device, forward, make_model, seed_everything


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda", "auto"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--epochs-estimate", type=int, default=20)
    parser.add_argument("--train-rows-estimate", type=int, default=6813)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.steps <= 5 or not 1 <= args.batch_size <= 32:
        parser.error("Resource probe is bounded to 1–5 measured steps and batch size 1–32.")
    if args.output.exists():
        parser.error("Output exists; choose a new evidence file.")
    torch.set_num_threads(1)
    device = choose_device(args.device)
    tokenizer = get_tokenizer()
    frame = read_split(args.train).head(args.batch_size)
    rows = []
    for key, spec in NEURAL_MODELS.items():
        seed_everything(42)
        config = dict(
            model=key,
            embedding_dim=300 if key == "LSTM + Attention" else 150,
            hidden_dim=128,
            vocab_size=tokenizer.vocab_size if key == "LSTM + Attention" else len(tokenizer),
            freeze_embeddings=False,
        )
        model, module = make_model(config)
        model.to(device).train()
        data = encode_frame(frame, module, tokenizer, key)
        ids, mask, labels = [t.to(device) for t in data.tensors]
        opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.01)

        def step(
            model=model,
            opt=opt,
            ids=ids,
            mask=mask,
            labels=labels,
            key=key,
            threshold=spec.threshold,
        ):
            opt.zero_grad(set_to_none=True)
            out = forward(model, key, ids, mask, labels, threshold)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            opt.step()
            synchronize(device)

        step()  # Warm-up and Adam allocation, excluded from measured step time.
        started = perf_counter()
        for _ in range(args.steps):
            step()
        seconds = (perf_counter() - started) / args.steps
        count = sum(p.numel() for p in model.parameters())
        row = dict(
            model=key,
            device=str(device),
            batch_size=len(frame),
            measured_steps=args.steps,
            seconds_per_train_step=seconds,
            parameters=count,
            fp32_parameter_bytes=count * 4,
            approx_parameter_gradient_adam_bytes=count * 16,
            estimated_training_only_seconds_per_epoch=math.ceil(
                args.train_rows_estimate / len(frame)
            )
            * seconds,
            estimated_training_only_seconds_total=args.epochs_estimate
            * math.ceil(args.train_rows_estimate / len(frame))
            * seconds,
            approximate_best_plus_last_checkpoint_bytes=count * 16,
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
        del step, opt, model, data, ids, mask, labels
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output,
        dict(
            machine=platform.machine(),
            torch=str(torch.__version__),
            estimated_train_rows=args.train_rows_estimate,
            estimated_epochs=args.epochs_estimate,
            models=rows,
            caveat="Extrapolation from a few full-width steps, not a measured full training run. Excludes preprocessing, Dev passes, checkpoint I/O, backend warm-up and thermal effects. Parameter-memory calculation excludes activations and framework overhead. SVM has fitting time, not epochs.",
        ),
    )


if __name__ == "__main__":
    main()
