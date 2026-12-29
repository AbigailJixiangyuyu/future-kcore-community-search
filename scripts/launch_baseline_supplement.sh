#!/usr/bin/env bash
set -euo pipefail
cd -P "$(dirname "$(realpath "$0")")/.."
umask 077
batch=$(mktemp -d "$PWD/results/baseline_supplement_$(date -u +%Y%m%d_%H%M%S)_XXXXXX")
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2 MKL_NUM_THREADS=2
nohup setsid "$PWD/.venv/bin/python" -B -u -m scripts.baseline_supplement "$batch" "$@" \
  </dev/null >"$batch/supervisor.log" 2>&1 &
pid=$!
echo "$pid" > "$batch/supervisor.pid"
echo "$batch"
