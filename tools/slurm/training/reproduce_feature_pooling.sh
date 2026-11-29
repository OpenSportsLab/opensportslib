#!/usr/bin/env bash
# Prepare feature datasets and queue NetVLAD/NetVLAD++ families independently.
set -euo pipefail
if [[ $# -eq 0 || "${1:-}" == "--help" ]]; then
    echo 'Usage: bash tools/slurm/training/reproduce_feature_pooling.sh DATA_ROOT [--dry-run] [queue_experiments.py options]'
    if [[ $# -eq 0 ]]; then exit 2; fi
    exit 0
fi
dataset_root="$1"
shift
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
exec "${PYTHON_BIN:-python}" "$repo_root/tools/slurm/queue_experiments.py" \
    --algorithm netvlad --algorithm netvladpp --data-root "$dataset_root" "$@"
