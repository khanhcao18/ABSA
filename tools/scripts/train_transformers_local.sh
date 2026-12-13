#!/usr/bin/env bash
# Full experiments, launched manually by the user after reviewing smoke evidence.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ "$(uname -s)" == "Darwin" && "${ABSA_CAFFEINATED:-0}" != "1" ]] && command -v caffeinate >/dev/null 2>&1; then
  exec caffeinate -dimsu env ABSA_CAFFEINATED=1 bash "$0" "$@"
fi
models=("$@")
if [[ ${#models[@]} -eq 0 ]]; then models=(phobert bamibert); fi
for model in "${models[@]}"; do
  case "$model" in phobert|bamibert|goibert) ;; *) echo "Local script supports phobert/bamibert/optional goibert. Use CUDA command for CafeBERT." >&2; exit 2;; esac
done
root=experiments/exp01b_sota
mkdir -p "$root/logs" "$root/runs"
.venv/bin/python -m absa audit-transformers > "$root/logs/preflight_experiment1a.log" 2>&1
if [[ " ${models[*]} " == *" phobert "* ]]; then .venv/bin/python -m absa.cli.setup_transformers --segmenter; fi
.venv/bin/python -m absa.cli.audit_transformer_data --models "${models[@]}" cafebert | tee "$root/logs/preflight_data_$(date +%Y%m%d_%H%M%S).log"
.venv/bin/python - "${models[@]}" <<'PY'
import json,sys
from pathlib import Path
pointer=json.loads(Path('experiments/exp01b_sota/protocols/latest.json').read_text())
manifest=json.loads(Path(pointer['manifest']).read_text())
if manifest['status']!='verified_for_listed_encoders' or any(m not in manifest['models'] for m in sys.argv[1:]):
    raise SystemExit('Requested encoder not certified by data audit; inspect audit output. No full training launched.')
PY
for model in "${models[@]}"; do
  output="$root/runs/${model}_${ABSA_RUN_SUFFIX:-seed42}"
  if [[ -d "$output" && -n "$(ls -A "$output")" ]]; then
    if .venv/bin/python - "$output" "${ABSA_MICRO_BATCH:-8}" "${ABSA_ACCUMULATION:-2}" "$model" <<'PY'
import json,sys,csv
from pathlib import Path
import torch
p=Path(sys.argv[1])
try:
    status=json.loads((p/'status.json').read_text())
    config=json.loads((p/'config.json').read_text())
    history=list(csv.DictReader((p/'history.csv').open()))
    best=torch.load(p/'best.pt',map_location='cpu',weights_only=True)
    last=torch.load(p/'last.pt',map_location='cpu',weights_only=True)
    from transformer_absa.common import MODELS
    from training.data import sha256
    assert config['batch_size']==int(sys.argv[2]) and config['gradient_accumulation_steps']==int(sys.argv[3])
    assert config['model_name']==sys.argv[4] and config['revision']==MODELS[sys.argv[4]]['revision']
    expected={'learning_rate':2e-5,'max_length':128,'seed':42,'weight_decay':.01,'warmup_ratio':.1,'dropout':.1,'patience':2,'gradient_checkpointing':True}
    assert all(config[k]==v for k,v in expected.items())
    assert all(sha256(v['path'])==v['sha256'] for v in config['datasets'].values())
    assert status['status']=='complete' and not config['smoke'] and config['epochs']==5
    assert len(history)==status['completed_epochs']==last['epoch']
    assert best['epoch']==status['best_epoch']
    assert last['epoch']==5 or status['early_stopped']
except Exception:
    raise SystemExit(1)
PY
    then echo "Verified complete; skipping $output"; continue
    else echo "Existing incomplete/unverified run: $output. Preserved. Resume last.pt into a NEW directory using README instructions." >&2; exit 2
    fi
  fi
  log="$root/logs/${model}_seed42_$(date +%Y%m%d_%H%M%S).log"
  echo "FULL fine-tuning: $model; log=$log"
  HF_HUB_DISABLE_XET=1 .venv/bin/python -u -m absa.cli.train_transformer \
    --model-name "$model" --output "$output" \
    --epochs 5 --learning-rate 2e-5 \
    --batch-size "${ABSA_MICRO_BATCH:-8}" \
    --gradient-accumulation-steps "${ABSA_ACCUMULATION:-2}" \
    --max-length 128 --weight-decay 0.01 --warmup-ratio 0.1 \
    --sentiment-loss-weight 1 --clip-norm 1 --dropout 0.1 \
    --seed 42 --patience 2 --gradient-checkpointing \
    --device "${ABSA_DEVICE:-mps}" 2>&1 | tee "$log"
done
echo "Training complete. Review Dev histories before final Test evaluation; see experiments/exp01b_sota/README.md."
