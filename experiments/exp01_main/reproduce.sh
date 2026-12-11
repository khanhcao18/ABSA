#!/usr/bin/env bash
set -euo pipefail
# Run from the repository root. Use a new output directory.
experiment_output="${1:-experiments/exp01_main_reproduction}"
.venv/bin/python -m pytest tests/test_experiment01.py -q
.venv/bin/python run_experiment01.py --output "$experiment_output" --batch-size 32 --repeats 3
