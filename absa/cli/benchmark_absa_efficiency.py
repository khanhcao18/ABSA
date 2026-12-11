"""Same-CPU timing for 1A and full Transformer runs: batch median/p95 and throughput."""

import argparse
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from experiment01.predictors import NeuralPredictor, SVMPredictor
from training.data import transform_for
from training.models import forward
from transformer_absa.common import fresh_directory, write_csv, write_json
from transformer_absa.evaluation import (
    benchmark,
    frozen_frame,
    load_protocol,
    validate_predictor_protocol,
)
from transformer_absa.predictor import TransformerPredictor
from transformer_absa.runtime import hardware


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--include-baselines", action="store_true")
    p.add_argument("--transformer-runs", nargs="*", default=[])
    p.add_argument("--protocol", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if not args.include_baselines and not args.transformer_runs:
        p.error("Select baseline and/or Transformer runs")
    if args.batch_size < 1 or args.repeats < 2:
        p.error("Positive batch size and >=2 repeats required")
    path, protocol = load_protocol(args.protocol)
    frame, _, _ = frozen_frame(path, protocol)
    texts = list(frame.comment)
    output = fresh_directory(args.output)
    torch.set_num_threads(1)
    device = torch.device("cpu")
    tasks = []
    if args.include_baselines:
        tasks.extend(
            [
                ("neural", Path("experiments/runs") / name)
                for name in [
                    "lstm_raw_seed42",
                    "lstm_attention_seed42",
                    "joint_share_seed42",
                    "joint_without_share_seed42",
                ]
            ]
        )
        tasks.append(("svm", Path("experiments/runs/svm_seed42")))
    tasks.extend(("transformer", Path(run)) for run in args.transformer_runs)
    rows = []
    with threadpool_limits(limits=1):
        for kind, run in tasks:
            print("Measuring CPU inference:", run, flush=True)
            if kind == "transformer":
                predictor = TransformerPredictor(run, "cpu")
                validate_predictor_protocol(predictor, protocol)
                if predictor.config["smoke"]:
                    raise ValueError("Smoke runs do not enter the final efficiency benchmark")

                def prepare(texts, adapter=predictor):
                    return adapter.inputs(texts)

                def encoded_forward(encoded, adapter=predictor):
                    return adapter.model(encoded["input_ids"], encoded["attention_mask"])
            elif kind == "neural":
                predictor = NeuralPredictor(run)

                def prepare(texts, adapter=predictor):
                    return adapter.inputs(texts)

                def encoded_forward(encoded, adapter=predictor):
                    return forward(
                        adapter.model,
                        adapter.name,
                        encoded["input_ids"],
                        encoded["attention_mask"],
                        None,
                        adapter.default_threshold,
                    )
            else:
                predictor = SVMPredictor(run)

                def prepare(texts, adapter=predictor):
                    return adapter.vectorizer.transform([transform_for("SVM")(t) for t in texts])

                def encoded_forward(features, adapter=predictor):
                    return adapter.model.predict(features)

            _, timing = benchmark(
                predictor,
                texts,
                args.batch_size,
                args.repeats,
                device,
                prepare,
                encoded_forward,
                transformer=kind == "transformer",
            )
            write_json(output / (run.name + ".json"), timing)
            row = dict(
                model=predictor.name,
                run=str(run),
                samples=len(texts),
                evaluation_version=protocol["version"],
                batch_size=args.batch_size,
                repeats=args.repeats,
                hardware=hardware(device),
                precision="float32 neural; native libsvm float64 for SVM",
                **{"e2e_" + k: v for k, v in timing["end_to_end"].items() if k != "note"},
                **{
                    "model_" + k: v
                    for k, v in timing["encoded_model_forward"].items()
                    if k != "note"
                },
            )
            rows.append(row)
            write_json(output / "efficiency.json", rows)
            write_csv(
                output / "efficiency.csv",
                [{k: v for k, v in r.items() if k != "hardware"} for r in rows],
            )
            del predictor, prepare, encoded_forward
    print("Saved", output)


if __name__ == "__main__":
    main()
