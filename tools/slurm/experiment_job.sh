#!/usr/bin/env bash
# Resources are supplied by queue_experiments.py; this wrapper also serves CPU jobs.
set -eo pipefail
source "$1"
conda activate "$2"
shift 2
set -u
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENCV_FFMPEG_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ "${1:-}" == "--gpu" ]]; then
    shift
    exec srun --ntasks=1 python "$@"
fi
exec python "$@"
