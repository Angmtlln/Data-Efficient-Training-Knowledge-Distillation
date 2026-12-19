#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${EXPERIMENT_PYTHON:=python}"
export TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p outputs/contrast_polarity/logs
for seed in 1103 1201 1301 1401 1501; do
  for method in roots opposite same; do
    if command -v pmset >/dev/null 2>&1; then
      battery=$(pmset -g batt)
      percent=$(printf '%s\n' "$battery" | sed -nE 's/.*[[:space:]]([0-9]+)%;.*/\1/p' | head -1)
      if [[ "$battery" == *discharging* && "$percent" =~ ^[0-9]+$ ]] && (( percent < 40 )); then
        echo "Stopped before next training: battery is at ${percent}%." >&2
        exit 2
      fi
    fi
    free_kb=$(df -Pk . | awk 'NR==2 {print $4}')
    if (( free_kb < 12582912 )); then
      echo 'Stopped before next training: less than 12 GiB is free.' >&2
      exit 2
    fi
    echo "$(date '+%F %T') starting $method seed $seed"
    "$EXPERIMENT_PYTHON" experiments/04_len_forgetting/train.py \
      --selection "results/contrast_polarity/selections/${method}__s${seed}.json" \
      --training-seed "$seed" --output results/contrast_polarity/runs \
      --checkpoint-root outputs/contrast_polarity/checkpoints \
      >> "outputs/contrast_polarity/logs/${method}__s${seed}.log" 2>&1
    echo "$(date '+%F %T') completed $method seed $seed"
  done
done
