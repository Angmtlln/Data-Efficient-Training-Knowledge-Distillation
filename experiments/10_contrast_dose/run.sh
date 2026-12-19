#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${EXPERIMENT_PYTHON:=python}"
export TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
mkdir -p outputs/contrast_dose/logs
for seed in 1103 1201 1301 1401 1501; do
  for count in 0 62 111; do
    free_kb=$(df -Pk . | awk 'NR==2 {print $4}')
    if (( free_kb < 10485760 )); then
      echo 'Stopped: less than 10 GiB is free.' >&2
      exit 2
    fi
    runid="dose_${count}__ss${seed}__ts${seed}"
    echo "$(date '+%F %T') starting $runid"
    "$EXPERIMENT_PYTHON" experiments/04_len_forgetting/train.py \
      --selection "results/contrast_dose/selections/${count}__s${seed}.json" \
      --training-seed "$seed" --output results/contrast_dose/runs \
      --checkpoint-root outputs/contrast_dose/checkpoints \
      >> "outputs/contrast_dose/logs/${count}__s${seed}.log" 2>&1
    "$EXPERIMENT_PYTHON" experiments/10_contrast_dose/prune.py "$runid"
    echo "$(date '+%F %T') completed $runid"
  done
done
