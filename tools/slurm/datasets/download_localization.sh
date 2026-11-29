#!/usr/bin/env bash
# Submit each localization collection as an independent CPU Slurm job.
set -euo pipefail

if [[ $# -eq 0 || "$1" == "--help" || "$1" == "-h" ]]; then
    cat <<'USAGE'
Usage: bash tools/slurm/datasets/download_localization.sh ROOT [OPTIONS]

ROOT is the persistent dataset folder, e.g. /ibex/scratch/$USER/opensportslib/data.
By default, submit FineDiving, FineGym, FigureSkating, Tennis, SoccerNet AS and
SoccerNet BAS, their reference annotations, and the ResNet-PCA512/Baidu feature
views for SoccerNet AS. No training jobs are submitted.

Options are forwarded to queue_experiments.py:
  --dataset KEY          Prepare only this collection (repeatable).
  --dry-run              Print jobs without writes or Slurm submissions.
  --resource PROFILE.KEY=VALUE   Override resources, e.g. prepare.mem=90G.
  --account ACCOUNT      Slurm account.
  --output-root PATH     Override the default ROOT/.jobs report directory.

Dataset keys: finediving, finegym, figureskating, tennis, soccernet, soccernetball.
Feature keys: soccernet_features_resnet_pca512, soccernet_features_baidu.
Use --dataset references or --dataset pretrained to fetch supporting assets alone.
Run from an environment with PyYAML; jobs use the campaign's Conda environment.
USAGE
    if [[ $# -eq 0 ]]; then exit 2; fi
    exit 0
fi

dataset_root="$1"
shift
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
exec "${PYTHON_BIN:-python}" "$repo_root/tools/slurm/queue_experiments.py" \
    --datasets-only --data-root "$dataset_root" "$@"
