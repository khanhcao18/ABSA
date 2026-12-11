"""Adapt the existing Kaggle cell sequence to Colab and persistent Drive outputs."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kaggle.generate_notebooks import code, md  # noqa: E402

DIRECTORY = Path(__file__).resolve().parent


def notebook(model):
    batch = 1 if model == "cafebert" else 8
    cells = [
        md(f"""# {model} — Experiment 1B on Google Colab
Full encoder fine-tuning; one NVIDIA CUDA GPU; no LoRA. Upload `absa_colab.zip` to **MyDrive/ABSA_Experiment1B/** before starting. Import this notebook into Colab, select a GPU runtime (T4 if available), and run cells top to bottom. Model access: add a private Read token as Colab Secret `HF_TOKEN` and grant this notebook access. Never paste credentials into cells.

Repository: `https://github.com/khanhcao18/ABSA.git` → `/content/ABSA/`. The verified ZIP overlays the exact current training/data files, so unpushed local changes are included without requiring any commit/push. Persistent outputs go to Google Drive; downloaded pretrained models and preprocessing caches stay on temporary local disk.

Checkpoints commit **after every completed epoch**. On a fresh runtime this notebook automatically resumes the latest compatible interrupted run into a NEW attempt. It replays the unfinished epoch, not the last batch. A disconnect during the first epoch requires an explicit restart. Do not run two notebooks for the same model/output root concurrently."""),
        code(f"""from pathlib import Path
MODEL = {model!r}
REPOSITORY = Path('/content/ABSA')
GITHUB_URL = 'https://github.com/khanhcao18/ABSA.git'
CLONE_GITHUB = True  # False permits ZIP-only operation if repository access is unavailable
DRIVE_ROOT = Path('/content/drive/MyDrive/ABSA_Experiment1B')
PACKAGE = DRIVE_ROOT / 'absa_colab.zip'
MICRO_BATCH = {batch}
ACCUMULATION = {16 // batch}
NUM_WORKERS = 2
RESUME_FROM = 'auto'  # or an explicit Drive path to last.pt; None starts fresh
FRESH_RUN = False  # explicit restart after failure before any epoch was saved
RUN_FULL_TRAINING = True
RUN_FINAL_EVALUATION = True  # freeze Dev choices before executing Test
MAKE_RESULTS_ZIP = False  # outputs already persist in Drive; avoid another large copy
INCLUDE_RESUME_IN_ZIP = False
assert MICRO_BATCH * ACCUMULATION == 16
"""),
        md("## 1. Verify GPU and inspect allocated memory"),
        code("""import subprocess
import torch
if not torch.cuda.is_available():
    raise RuntimeError('Select Runtime > Change runtime type > GPU (T4 if offered), then reconnect.')
print('Existing Torch:', torch.__version__, 'CUDA:', torch.version.cuda)
for i in range(torch.cuda.device_count()):
    gpu = torch.cuda.get_device_properties(i)
    print(i, gpu.name, round(gpu.total_memory / 1024**3, 2), 'GiB')
print('Full fine-tuning uses only cuda:0.')
subprocess.run(['nvidia-smi'], check=True)
"""),
        md("## 2. Mount Google Drive — authorize access interactively"),
        code("""from google.colab import drive
drive.mount('/content/drive')
DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
if not PACKAGE.is_file():
    raise FileNotFoundError(f'Upload absa_colab.zip from your Mac to {PACKAGE} using Google Drive, then rerun this cell. Frozen data/manifests are inside that ZIP.')
"""),
        md("## 3. Clone GitHub into /content/ABSA (without downloading old checkpoints)"),
        code("""import os
if CLONE_GITHUB and not REPOSITORY.exists():
    git_env = dict(os.environ, GIT_TERMINAL_PROMPT='0', GIT_LFS_SKIP_SMUDGE='1')
    try:
        subprocess.run(['git', 'clone', '--depth', '1', '--filter=blob:none', '--no-checkout', GITHUB_URL, str(REPOSITORY)], check=True, env=git_env)
        paths = ['/colab/', '/kaggle/', '/transformer_absa/', '/training/', '/experiment01/',
                 '/train_transformer.py', '/evaluate_transformer.py', '/audit_transformer_data.py',
                 '/verify_transformer_smoke.py', '/setup_transformers.py', '/evaluation.py', '/m_ml.py']
        subprocess.run(['git', '-C', str(REPOSITORY), 'sparse-checkout', 'set', '--no-cone', *paths], check=True, env=git_env)
        subprocess.run(['git', '-C', str(REPOSITORY), 'checkout'], check=True, env=git_env)
    except subprocess.CalledProcessError as error:
        raise RuntimeError('GitHub clone failed. Verify repository access, or set CLONE_GITHUB=False and use the complete verified ZIP. No token is needed for ZIP-only operation.') from error
elif REPOSITORY.exists():
    print('Existing repository retained; no pull/reset/delete is performed.')
REPOSITORY.mkdir(parents=True, exist_ok=True)
"""),
        md("## 4. Apply the verified portable training package and frozen data"),
        code("""import hashlib
import json
import sys
import zipfile
bootstrap = Path('/content/absa_colab_bootstrap')
bootstrap.mkdir(exist_ok=True)
with zipfile.ZipFile(PACKAGE) as z:
    manifest = json.loads(z.read('PACKAGE_MANIFEST.json'))
    for name in ['colab_support.py', 'kaggle_support.py']:
        source = z.read(name)
        if hashlib.sha256(source).hexdigest() != manifest['files'][name]:
            raise ValueError('Bootstrap integrity mismatch: ' + name)
        (bootstrap / name).write_bytes(source)
sys.path.insert(0, str(bootstrap))
import colab_support as support  # noqa: E402
support.prepare_package(PACKAGE, REPOSITORY)
os.chdir(REPOSITORY)
sys.path.insert(0, str(REPOSITORY))
# The overlay changes only this ephemeral Colab clone. Local Mac files/results remain untouched.
"""),
        md("## 5. Install minimal dependencies, retaining Colab Torch/CUDA"),
        code("""support.install_missing(MODEL)
support.shared.assert_cuda(platform='Google Colab')
# Only PhoBERT needs Java / py_vncorenlp. No MPS/macOS dependency is required.
"""),
        md("## 6. Verify exact splits, sample IDs and persistent audit paths"),
        code("""from datetime import datetime, timezone
print(support.shared.verify_package(REPOSITORY))
support.bind_protocols(DRIVE_ROOT)
support.check_storage(DRIVE_ROOT, MODEL)
SESSION = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
SETUP_LOGS = DRIVE_ROOT / 'logs' / (MODEL + '_setup_' + SESSION)
SETUP_LOGS.mkdir(parents=True, exist_ok=True)
# Original 1A: Train 6,813 / derived Dev 973 / clean frozen Test 2,217.
# Dataset hashes are preserved, not regenerated splits or official Dev substitutions.
"""),
        md("## 7. Download this encoder and audit preprocessing/tokenization"),
        code("""support.authenticate()  # Colab Secrets; never prints token contents
support.shared.download_pretrained(MODEL, log_directory=SETUP_LOGS)
PROTOCOL = support.shared.audited_protocol(MODEL, log_directory=SETUP_LOGS)
print('Certified protocol saved in Drive:', PROTOCOL.resolve())
# Additional leakage stops the run with a versioned proposal, never silent Test filtering.
"""),
        md("## 8. Select completed run or resume safely into a new attempt"),
        code("""selection = support.select_run(DRIVE_ROOT, MODEL, micro_batch=MICRO_BATCH,
                               accumulation=ACCUMULATION, num_workers=NUM_WORKERS,
                               resume=RESUME_FROM, fresh=FRESH_RUN)
RUN = selection['run']
RESUME_CHECKPOINT = selection['resume']
LOGS = DRIVE_ROOT / 'logs' / RUN.name
EVALUATION = DRIVE_ROOT / 'metrics' / RUN.name
LOGS.mkdir(parents=True, exist_ok=True)
print('Run:', RUN)
print('Resume:', RESUME_CHECKPOINT or 'none (fresh or already complete)')
print('Completed run reused:', selection['reused'])
commit = subprocess.run(['git', '-C', str(REPOSITORY), 'rev-parse', 'HEAD'], capture_output=True, text=True)
session_info = dict(model=MODEL, github_commit=commit.stdout.strip() if commit.returncode == 0 else None,
                    overlay_sha256=support.shared.sha(PACKAGE), overlay_is_authoritative=True,
                    micro_batch=MICRO_BATCH, accumulation=ACCUMULATION, resume=str(RESUME_CHECKPOINT),
                    protocol=str(PROTOCOL.resolve()), checkpoint_interval='every completed epoch')
(LOGS / ('session_' + SESSION + '.json')).write_text(json.dumps(session_info, indent=2))
"""),
        md("## 9. Real small CUDA smoke test (Train/Dev only)"),
        code("""if not selection['reused']:
    SMOKE = DRIVE_ROOT / 'smoke_tests' / (MODEL + '_' + SESSION)
    support.shared.run_logged(support.training_command(MODEL, SMOKE, smoke=True,
                                   micro_batch=MICRO_BATCH, accumulation=ACCUMULATION,
                                   num_workers=NUM_WORKERS), LOGS / 'smoke_train.log')
    support.shared.run_logged([sys.executable, 'verify_transformer_smoke.py', '--run', SMOKE,
                               '--device', 'cuda'], LOGS / 'smoke_reload.log')
    support.shared.prune_verified_smoke(SMOKE)
    torch.cuda.empty_cache()
else:
    print('Completed full run retained; no unnecessary smoke retraining.')
# 64 Train / 8 Dev; verified save/reload and encoder updates. Smoke metrics are not benchmark results.
# After verification, only smoke tensors are pruned; Drive keeps logs/config/predictions.
"""),
        md("## 10. Full fine-tuning with epoch checkpoints on Drive"),
        code("""if RUN_FULL_TRAINING and not selection['reused']:
    support.shared.run_logged(support.training_command(MODEL, RUN,
                                   micro_batch=MICRO_BATCH, accumulation=ACCUMULATION,
                                   num_workers=NUM_WORKERS, resume=RESUME_CHECKPOINT),
                              LOGS / 'full_training.log')
elif selection['reused']:
    print('Completed run reused:', RUN)
else:
    print('Full training disabled. Set RUN_FINAL_EVALUATION=False for smoke-only runs.')
# Maximum 5 epochs, LR 2e-5, effective batch 16, seed 42, AdamW,
# FP16 AMP/GradScaler, gradient checkpointing, dynamic training padding, clip 1.
# Dev Pair Micro-F1 alone selects best checkpoint and threshold; no Test tuning.
# last.pt contains optimizer/scheduler/scaler/RNG/history at every completed epoch.
# During checkpoint publication previous_best is retained until last.pt commits.
# On disconnect: reconnect, mount Drive and rerun this notebook with RESUME_FROM='auto'.
# Never launch two processes for this same model/output root simultaneously.
"""),
        md("## 11. Final evaluation with the existing frozen protocol"),
        code("""if RUN_FINAL_EVALUATION:
    if not support.shared.is_complete(RUN):
        raise RuntimeError('A completed full run is required; never evaluate smoke on Test.')
    if (EVALUATION / 'status.json').exists():
        state = json.loads((EVALUATION / 'status.json').read_text())
        if state['status'] != 'complete':
            raise RuntimeError('Existing incomplete evaluation preserved; choose a new EVALUATION directory.')
        print('Existing final results retained:', EVALUATION)
    else:
        if EVALUATION.exists() and any(EVALUATION.iterdir()):
            raise RuntimeError('Partial evaluation preserved; set EVALUATION to a new Drive directory before retrying.')
        support.shared.run_logged([sys.executable, 'evaluate_transformer.py', '--run', RUN,
                                   '--output', EVALUATION, '--protocol', PROTOCOL, '--final-test',
                                   '--device', 'cuda', '--batch-size', '1', '--repeats', '3'],
                                  LOGS / 'final_evaluation.log')
# FP32 final inference, same batch 1/repeats 3 across all four Colab notebooks.
# Do not compare GPU timings directly with the original Mac CPU timings.
"""),
        md("## 12. Save curves, metrics, predictions and optional downloadable ZIP"),
        code("""if RUN_FINAL_EVALUATION:
    support.shared.figures(RUN, EVALUATION)
    print(json.loads((EVALUATION / 'metrics.json').read_text()))
    print('Persistent checkpoint/tokenizer/config/history:', RUN)
    print('Persistent Test metrics/predictions/raw logits/figures:', EVALUATION)
    if MAKE_RESULTS_ZIP:
        archive = DRIVE_ROOT / (RUN.name + '_results.zip')
        if not archive.exists():
            support.shared.results_archive(RUN, EVALUATION, archive,
                                            include_resume=INCLUDE_RESUME_IN_ZIP,
                                            log_directory=LOGS)
        print('Download from Google Drive:', archive)
# Download files/folders from drive.google.com to your Mac. Saving the notebook
# alone does not preserve /content; these outputs are explicitly on mounted Drive.
# Keep the Drive folder private and inspect actual quota before large model runs.
"""),
    ]
    if model == "cafebert":
        cells.insert(
            1,
            md(
                "**CafeBERT:** approximately 559M parameters. Start with microbatch 1 × accumulation 16, FP16 and checkpointing. Full AdamW still needs substantial host RAM, VRAM and Drive space; fitting a standard T4/Colab RAM allocation is NOT guaranteed. If smoke OOMs, preserve the logs and choose a larger GPU/high-RAM runtime. No automatic LoRA, encoder freezing or input-length change occurs."
            ),
        )
    for i, cell in enumerate(cells):
        cell["id"] = f"{model}-colab-{i:02d}"
    return dict(
        nbformat=4,
        nbformat_minor=5,
        metadata=dict(
            kernelspec=dict(display_name="Python 3", language="python", name="python3"),
            language_info=dict(name="python"),
            accelerator="GPU",
            colab=dict(provenance=[]),
        ),
        cells=cells,
    )


if __name__ == "__main__":
    for name in ["phobert", "bamibert", "goibert", "cafebert"]:
        path = DIRECTORY / f"train_{name}.ipynb"
        path.write_text(json.dumps(notebook(name), ensure_ascii=False, indent=1) + "\n")
        print(path)
