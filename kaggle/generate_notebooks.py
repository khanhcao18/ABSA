"""Generate four plain-Python Jupyter notebooks; never execute training locally."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def md(text):
    return dict(cell_type="markdown", metadata={}, source=text.splitlines(keepends=True))


def code(text):
    return dict(
        cell_type="code",
        execution_count=None,
        metadata={},
        outputs=[],
        source=text.splitlines(keepends=True),
    )


def notebook(model):
    batch = 1 if model == "cafebert" else 8
    cells = [
        md(f"""# {model} — Experiment 1B on Kaggle CUDA
Upload **absa_kaggle.zip** as a **private** Kaggle Dataset, attach it with Add Input, enable Internet and a GPU accelerator. Create a Read-token Secret named `HF_TOKEN` for gated models and grant this notebook access. Never paste tokens into code.

This notebook uses **one GPU (cuda:0)** even if Kaggle provides two T4s. It keeps the frozen 6,813/973/2,217 protocol and full encoder fine-tuning. Full training runs only when you execute the training cell. Existing complete local PhoBERT need not be retrained unless you deliberately want a new CUDA run.

Resume only from a matching `last.pt` together with sibling best.pt/best.json, encoder config and tokenizer. Set a NEW RUN_NAME when recovering. Do not choose public notebook/dataset visibility for the supplied research data."""),
        code(f"""from pathlib import Path
MODEL = {model!r}
RUN_NAME = MODEL + "_kaggle_seed42"
PROJECT = Path("/kaggle/working/absa_project")
OUTPUTS = Path("/kaggle/working/absa_outputs")
RUN = OUTPUTS / RUN_NAME
EVALUATION = OUTPUTS / (RUN_NAME + "_evaluation")
SMOKE = OUTPUTS / (MODEL + "_cuda_smoke")
LOGS = OUTPUTS / (RUN_NAME + "_logs")
MICRO_BATCH = {batch}
ACCUMULATION = {16 // batch}
PRECISION = "fp16"
NUM_WORKERS = 2
RESUME_FROM = None  # e.g. Path('/kaggle/input/my-checkpoint/.../last.pt'); keep matching flags
RUN_FULL_TRAINING = True
RUN_FINAL_EVALUATION = True  # only after you have frozen all Dev choices
INCLUDE_RESUME_IN_ZIP = False  # last.pt can be large; best/tokenizer/config are always exported
KEEP_SMOKE_CHECKPOINTS = False  # prune only after a successful actual save/reload verification
assert MICRO_BATCH * ACCUMULATION == 16
"""),
        md("## 1. Verify GPU before doing any training"),
        code("""import torch
import subprocess
if not torch.cuda.is_available():
    raise RuntimeError("Enable Kaggle GPU acceleration first; this notebook will not train on CPU.")
print("Existing Torch:", torch.__version__, "CUDA:", torch.version.cuda)
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(i, p.name, round(p.total_memory / 1024**3, 2), "GiB")
print("Only cuda:0 is used. Selecting two T4s does not enable DDP.")
subprocess.run(["nvidia-smi"], check=True)
"""),
        md("## 2. Locate the private uploaded ZIP and extract to writable storage"),
        code("""import os, zipfile, json, shutil, sys
zip_matches = list(Path('/kaggle/input').rglob('absa_kaggle.zip'))
manifest_matches = list(Path('/kaggle/input').rglob('PACKAGE_MANIFEST.json'))
if not PROJECT.exists():
    if not (len(zip_matches) == 1 or (not zip_matches and len(manifest_matches) == 1)):
        raise RuntimeError("Attach exactly one exported package Dataset before retrying.")
    PROJECT.mkdir(parents=True)
    if len(zip_matches) == 1:
        archive = zip_matches[0]
        print('Input ZIP:', archive)
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                target = (PROJECT / member.filename).resolve()
                if not target.is_relative_to(PROJECT.resolve()) or (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise RuntimeError('Unsafe archive member')
            z.extractall(PROJECT)
    elif not zip_matches and len(manifest_matches) == 1:
        # Kaggle can automatically unpack uploaded ZIPs into read-only Dataset files.
        source = manifest_matches[0].parent.resolve()
        print('Input extracted Dataset:', source)
        listing = json.loads(manifest_matches[0].read_text())
        for name in [*listing['files'], 'PACKAGE_MANIFEST.json']:
            original = (source / name).resolve()
            if not original.is_relative_to(source) or original.is_symlink():
                raise RuntimeError('Unsafe Dataset path')
            target = PROJECT / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
    else:
        raise RuntimeError('Attach exactly one exported ZIP or extracted package Dataset. Remove ambiguous inputs or set a new PROJECT path.')
else:
    print('Existing writable workspace retained; package hashes are checked below.')
os.chdir(PROJECT)
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
OUTPUTS.mkdir(parents=True, exist_ok=True)
"""),
        md("## 3. Install only missing/incompatible non-Torch dependencies"),
        code("""from kaggle_support import install_missing, assert_cuda
install_missing(MODEL)
assert_cuda()  # checks Torch >=2.6 and retains the existing CUDA installation
"""),
        md("## 4. Verify exported code, dataset hashes and frozen sample IDs"),
        code("""from kaggle_support import verify_package
print(verify_package(PROJECT))
# Official 1,112-review Dev is intentionally not substituted for the frozen derived Dev.
"""),
        md("## 5. Configure gated access and download this model only"),
        code("""from kaggle_support import authenticate, download_pretrained
authenticate()  # reads Kaggle Secrets without printing the token
snapshot = download_pretrained(MODEL)
"""),
        md("## 6. Audit this tokenizer against the frozen common protocol"),
        code("""from kaggle_support import audited_protocol
PROTOCOL = audited_protocol(MODEL)
print('Certified protocol:', PROTOCOL)
# New overlap stops this notebook. The audit preserves a versioned proposal;
# do not silently compare a different Test population with existing 1A scores.
"""),
        md("## 7. Small, real CUDA smoke test before full fine-tuning"),
        code("""from kaggle_support import run_logged, training_command, prune_verified_smoke
import json
if (SMOKE / 'reload_cuda.json').exists():
    smoke_result = json.loads((SMOKE / 'reload_cuda.json').read_text())
    assert smoke_result['status'] == 'passed'
    print('Existing real CUDA smoke evidence retained.')
else:
    if SMOKE.exists() and any(SMOKE.iterdir()):
        raise RuntimeError('Incomplete smoke directory preserved. Choose a NEW SMOKE directory after fixing its error.')
    command = training_command(MODEL, SMOKE, smoke=True, precision=PRECISION,
                               micro_batch=MICRO_BATCH, accumulation=ACCUMULATION,
                               num_workers=NUM_WORKERS)
    # 64 Train / 8 Dev, one epoch; four accumulated optimizer update opportunities.
    command[command.index('--train-limit') + 1] = '64'
    run_logged(command, LOGS / 'smoke_train.log')
    run_logged([sys.executable, 'verify_transformer_smoke.py', '--run', SMOKE,
                '--device', 'cuda'], LOGS / 'smoke_reload.log')
if not KEEP_SMOKE_CHECKPOINTS:
    prune_verified_smoke(SMOKE)
# Logs/config/metrics and actual Dev predictions remain; smoke scores are NOT benchmark results.
torch.cuda.empty_cache()
"""),
        md("## 8. Full fine-tuning — Dev-only checkpoint/threshold selection"),
        code("""from kaggle_support import is_complete
if RUN_FULL_TRAINING:
    if is_complete(RUN):
        print('Verified completed full run retained:', RUN)
    else:
        if RUN.exists() and any(RUN.iterdir()):
            raise RuntimeError('Existing incomplete run preserved. Set RESUME_FROM and a NEW RUN_NAME/output before retrying.')
        run_logged(training_command(MODEL, RUN, precision=PRECISION,
                                    micro_batch=MICRO_BATCH, accumulation=ACCUMULATION,
                                    resume=RESUME_FROM, num_workers=NUM_WORKERS), LOGS / 'full_training.log')
else:
    print('Full training disabled; do not interpret smoke metrics as final results.')
# best.pt, last.pt, tokenizer/, encoder/config.json, history.csv/json, best.json,
# threshold curves, RNG/scaler/optimizer/scheduler states and hardware metadata are saved in RUN.
"""),
        md("## 9. Final Test evaluation on exactly the certified frozen IDs"),
        code("""if RUN_FINAL_EVALUATION:
    if not is_complete(RUN):
        raise RuntimeError('A completed FULL run is required for final Test evaluation.')
    if (EVALUATION / 'status.json').exists():
        state = json.loads((EVALUATION / 'status.json').read_text())
        assert state['status'] == 'complete'
        print('Existing final results retained:', EVALUATION)
    else:
        run_logged([sys.executable, 'evaluate_transformer.py', '--run', RUN,
                    '--output', EVALUATION, '--protocol', PROTOCOL, '--final-test',
                    '--device', 'cuda', '--batch-size', '1', '--repeats', '3'], LOGS / 'final_evaluation.log')
# Dev and Test inference are float32 for consistent threshold semantics.
# All four notebooks use batch 1 for matched evaluation timing. Never directly
# compare these GPU timings with the earlier Mac CPU timings.
"""),
        md("## 10. Actual metrics, predictions and publication figures"),
        code("""from kaggle_support import figures
if RUN_FINAL_EVALUATION:
    figures(RUN, EVALUATION)
    print(json.loads((EVALUATION / 'metrics.json').read_text()))
    print('Predictions/logits/scores:', EVALUATION / 'predictions.jsonl')
    print('Compact comparison with actual 1A results:', EVALUATION / 'comparison_1c.csv')
"""),
        md("## 11. Download results and checkpoint; preserve session outputs"),
        code("""from kaggle_support import results_archive
if RUN_FINAL_EVALUATION:
    result_zip = OUTPUTS / (RUN_NAME + '_results.zip')
    if result_zip.exists():
        print('Existing results archive retained:', result_zip)
    else:
        results_archive(RUN, EVALUATION, result_zip,
                        include_resume=INCLUDE_RESUME_IN_ZIP, log_directory=LOGS)
    print('Download:', result_zip)
    from IPython.display import FileLink, display
    display(FileLink(str(result_zip)))
# Save Version (with outputs) on Kaggle before closing the session. The default
# ZIP omits last.pt to avoid duplication; download last.pt + siblings separately
# or enable INCLUDE_RESUME_IN_ZIP if you need portable recovery. For a failed
# run, save/download its outputs directly; no result ZIP is mislabelled complete.
"""),
    ]
    if model == "cafebert":
        cells.insert(
            1,
            md(
                "**CafeBERT memory:** approximately 559M parameters. A single T4 has limited VRAM; two T4s do not pool memory for this trainer. This notebook explicitly uses microbatch 1 × accumulation 16, FP16 AMP and gradient checkpointing. If smoke OOMs, preserve logs and use a larger GPU. There is no automatic LoRA/frozen-encoder fallback."
            ),
        )
    return dict(
        nbformat=4,
        nbformat_minor=5,
        metadata=dict(
            kernelspec=dict(display_name="Python 3", language="python", name="python3"),
            language_info=dict(name="python", version="3.11"),
            kaggle=dict(isGpuEnabled=True, isInternetEnabled=True),
        ),
        cells=cells,
    )


if __name__ == "__main__":
    for model in ["phobert", "bamibert", "goibert", "cafebert"]:
        path = ROOT / ("train_" + model + ".ipynb")
        result = notebook(model)
        for i, cell in enumerate(result["cells"]):
            cell["id"] = f"{model}-{i:02d}"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
        print(path)
