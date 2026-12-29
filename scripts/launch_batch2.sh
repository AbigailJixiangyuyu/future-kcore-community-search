#!/usr/bin/env bash
# One nohup supervisor per checkout. Resume reuses the original directory and deadlines.
set -euo pipefail
umask 077
cd -P "$(dirname "$(realpath "$0")")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR="$PWD/outputs/verification/numba"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1
mkdir -p "$NUMBA_CACHE_DIR"
extra=()
if [[ $# == 0 || ( $# == 2 && $1 == --edge-strategy && $2 =~ ^(legacy|paper)$ ) ]]; then
    run=$(mktemp -d "$PWD/outputs/batch2_$(date +%Y%m%d_%H%M%S)_XXXX")
    mode=--output-dir
    extra=("$@")
elif [[ $# == 2 && $1 == --stack-supplement-from && -s $2/summary.json ]]; then
    run=$(mktemp -d "$PWD/outputs/batch2_stack_$(date -u +%Y%m%d_%H%M%S)_XXXX")
    mode=--output-dir
    extra=(--stack-supplement-from "$(realpath "$2")")
elif [[ $# == 2 && $1 == --memory-supplement-from && -s $2/comparison.csv && -s $2/per_k.csv ]]; then
    run=$(mktemp -d "$PWD/outputs/batch2_memory_$(date -u +%Y%m%d_%H%M%S)_XXXX")
    mode=--output-dir
    extra=(--memory-supplement-from "$(realpath "$2")")
elif [[ $# == 2 && $1 == --resume && -s $2/summary.json ]]; then
    run=$(realpath "$2")
    mode=--resume
else
    echo "Usage: $0 [--edge-strategy legacy|paper | --resume RUN_DIRECTORY | --stack-supplement-from ORIGINAL_BATCH_DIRECTORY | --memory-supplement-from MERGED_DIR]" >&2
    exit 2
fi
nohup setsid "$PWD/.venv/bin/python" -B -u -m scripts.run_batch2 "$mode" "$run" "${extra[@]}" \
    >> "$run/nohup.log" 2>&1 < /dev/null &
pid=$!
printf 'pid=%s\nrun=%s\n' "$pid" "$run"
for attempt in {1..60}; do
    if ! kill -0 "$pid" 2>/dev/null; then
        tail -n 30 "$run/nohup.log" >&2
        exit 1
    fi
    if [[ -s $run/summary.json && -s $run/pid && $(cat "$run/pid") == "$pid" ]]; then
        echo "state=$run/summary.json"
        exit 0
    fi
    sleep 1
done
echo "Still checking inputs. See $run/nohup.log"
