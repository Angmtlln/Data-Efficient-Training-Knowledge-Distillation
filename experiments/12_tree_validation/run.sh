#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${EXPERIMENT_PYTHON:=python}"
export TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
mkdir -p outputs/tree_validation/logs
for seed in 1103 1201 1301; do
  for count in 0 111; do
    free_kb=$(df -Pk . | awk 'NR==2 {print $4}')
    if (( free_kb < 10485760 )); then
      echo 'Stopped: less than 10 GiB is free.' >&2
      exit 2
    fi
    runid="dose_${count}__ss${seed}__ts${seed}"
    echo "$(date '+%F %T') starting group validation $runid"
    "$EXPERIMENT_PYTHON" experiments/04_len_forgetting/train.py \
      --selection "results/contrast_dose/selections/${count}__s${seed}.json" \
      --validation-selection "results/tree_validation/selections/group_val__s${seed}.json" \
      --training-seed "$seed" --output results/tree_validation/runs \
      --checkpoint-root outputs/tree_validation/checkpoints \
      >> "outputs/tree_validation/logs/${count}__s${seed}.log" 2>&1
    "$EXPERIMENT_PYTHON" experiments/12_tree_validation/prune.py "$runid"
    echo "$(date '+%F %T') completed group validation $runid"
  done
done
