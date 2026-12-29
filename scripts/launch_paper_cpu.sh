#!/usr/bin/env bash
# Run the remaining Ours accuracy experiments in an isolated CPU-only batch.
set -euo pipefail
umask 077
cd -P "$(dirname "$(realpath "$0")")/.."
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
run=$(mktemp -d "$PWD/outputs/ours_paper_cpu_$(date -u +%Y%m%d_%H%M%S)_XXXXXX")
nohup setsid nice -n 12 "$PWD/.venv/bin/python" -B -u -m scripts.run_paper_cpu \
    --output-dir "$run" "$@" </dev/null >"$run/nohup.log" 2>&1 &
pid=$!
printf 'pid=%s\nrun=%s\n' "$pid" "$run"
for attempt in {1..60}; do
    if ! kill -0 "$pid" 2>/dev/null; then
        tail -n 30 "$run/nohup.log" >&2
        exit 1
    fi
    if [[ -s "$run/summary.json" && -s "$run/comparison.xlsx" ]]; then
        echo "$pid" >"$run/supervisor.pid"
        exit 0
    fi
    sleep 1
done
echo "Check $run/nohup.log for startup progress."
