#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${EXPERIMENT_PYTHON:=python}"
export TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
mkdir -p outputs/kmeans_comparison/logs
for seed in 1103 1201 1301 1401 1501; do
  for method in long_random cluster_random cluster_center; do
    runid="${method}__ss${seed}__ts${seed}"
    echo "Starting $runid"
    "$EXPERIMENT_PYTHON" experiments/04_len_forgetting/train.py --selection "results/kmeans_comparison/selections/${method}__s${seed}.json" --validation-selection "results/kmeans_comparison/selections/validation__s${seed}.json" --training-seed "$seed" --output results/kmeans_comparison/runs --checkpoint-root outputs/kmeans_comparison/checkpoints >> "outputs/kmeans_comparison/logs/${runid}.log" 2>&1
    "$EXPERIMENT_PYTHON" experiments/15_kmeans/prune.py "$runid"
    echo "Completed $runid"
  done
done
