"""Reuse single-model Colab setup cells and embed the shared batch orchestrator."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from colab.generate_notebooks import code, md, notebook  # noqa: E402


def generate():
    base = notebook("goibert")
    cells = [
        md("""# Experiment 1B — sequential full fine-tuning on Colab
Run selected models in this fixed order: **GoiBERT → PhoBERT → BamiBERT → CafeBERT**. Uses the existing `absa_colab.zip` unchanged, existing trainer/evaluator and original 1A splits. The four individual notebooks remain alternatives.

Mount Drive / clone or retain `/content/ABSA` / install dependencies once. All model work runs in sequential subprocesses; each CUDA context is released before the next model. Best selection is Dev Pair Micro-F1; full fine-tuning uses FP16, effective batch 16, LR 2e-5, maximum 5 epochs, seed 42 and gradient checkpointing. Never switches to LoRA.

Upload the existing ZIP to MyDrive/ABSA_Experiment1B/, enable a GPU runtime, grant HF_TOKEN Secret access where needed, then run top to bottom. Completed compatible training is reused; unfinished epochs replay from the last committed epoch in a new attempt. A failure before epoch 1 commits requires an explicit entry in FRESH_MODELS. Keep Drive data/results private. This is one interactive Colab session; GPU availability, runtime lifetime and actual Drive quota still apply."""),
        code("""from pathlib import Path
REPOSITORY = Path('/content/ABSA')
GITHUB_URL = 'https://github.com/khanhcao18/ABSA.git'
CLONE_GITHUB = True  # existing clone is retained; False permits ZIP-only setup
DRIVE_ROOT = Path('/content/drive/MyDrive/ABSA_Experiment1B')
PACKAGE = DRIVE_ROOT / 'absa_colab.zip'
MODELS_TO_TRAIN = ['goibert', 'phobert', 'bamibert', 'cafebert']
PROFILES = {'goibert': (8, 2), 'phobert': (8, 2), 'bamibert': (8, 2), 'cafebert': (1, 16)}
NUM_WORKERS = 2
RESUME_FROM = {}  # default auto; e.g. {'bamibert': Path('/content/drive/MyDrive/.../last.pt')}
FRESH_MODELS = []  # explicit fresh restart, e.g. ['bamibert'] after no epoch was saved
RUN_FINAL_EVALUATION = True  # execute Test only after Dev choices are frozen
STOP_ON_ERROR = False
CAFEBERT_MIN_FREE_GPU_GIB = 12.0  # conservative guard, not a guarantee of fitting
allowed = {'goibert', 'phobert', 'bamibert', 'cafebert'}
assert MODELS_TO_TRAIN and len(set(MODELS_TO_TRAIN)) == len(MODELS_TO_TRAIN)
assert set(MODELS_TO_TRAIN) <= allowed
assert set(FRESH_MODELS) <= set(MODELS_TO_TRAIN)
assert all(PROFILES[m][0] * PROFILES[m][1] == 16 for m in MODELS_TO_TRAIN)
"""),
    ]
    # Exact existing GPU, Drive, clone and package-bootstrap cells; no copied setup logic.
    cells.extend(base["cells"][2:10])
    cells += [
        md("## 5. Install and authenticate once for all selected models"),
        code("""# PhoBERT is the only selected model requiring Java / VnCoreNLP.
DEPENDENCY_MODEL = 'phobert' if 'phobert' in MODELS_TO_TRAIN else MODELS_TO_TRAIN[0]
support.install_missing(DEPENDENCY_MODEL)
support.shared.assert_cuda(platform='Google Colab')
support.authenticate()
print(support.shared.verify_package(REPOSITORY))
support.bind_protocols(DRIVE_ROOT)
# Actual caches stay on /content. Runs, logs, versioned audits and metrics stay on Drive.
"""),
        md("## 6. Sequential orchestration — existing trainer/evaluator only"),
        code((ROOT / "batch_runner.py").read_text().split("\n", 1)[1]),
        md("## 7. Run selected models, persisting progress after each model"),
        code("""BENCHMARK_FOLDER, BENCHMARK_ROWS, MODEL_STATUS = run_sequence(
    DRIVE_ROOT, MODELS_TO_TRAIN, profiles=PROFILES, num_workers=NUM_WORKERS,
    resume_from=RESUME_FROM, fresh_models=FRESH_MODELS,
    cafebert_min_gib=CAFEBERT_MIN_FREE_GPU_GIB,
    evaluate_final=RUN_FINAL_EVALUATION, stop_on_error=STOP_ON_ERROR,
)
"""),
        md("## 8. Combined actual benchmark and failures/skips"),
        code("""import pandas as pd
from IPython.display import display
if BENCHMARK_ROWS:
    table = pd.read_csv(BENCHMARK_FOLDER / 'benchmark.csv')
    display(table)
else:
    print('No verified final evaluations yet; no benchmark scores were invented.')
display(pd.DataFrame(MODEL_STATUS))
print('Persistent combined CSV/JSON and per-model status:', BENCHMARK_FOLDER)
print('Best/last/tokenizer/history:', DRIVE_ROOT / 'runs')
print('Metrics/predictions/raw logits/figures:', DRIVE_ROOT / 'metrics')
# Download from Google Drive. Reconnect and rerun with unchanged settings to resume.
# Checkpoints commit every completed epoch; the interrupted epoch is replayed.
# CafeBERT is skipped explicitly below the VRAM guard or after an observed CUDA OOM.
# Standard host RAM / Drive quota may also be insufficient; see preserved errors.
# Timing rows carry their actual measured GPU; compare latency only on matching hardware.
"""),
    ]
    for i, cell in enumerate(cells):
        cell["id"] = f"all-models-{i:02d}"
    base["cells"] = cells
    path = ROOT / "train_all_models.ipynb"
    path.write_text(json.dumps(base, ensure_ascii=False, indent=1) + "\n")
    return path


if __name__ == "__main__":
    print(generate())
