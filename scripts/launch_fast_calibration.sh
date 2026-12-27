#!/usr/bin/env bash
# Local server B launcher. Use this checkout's Python environment.
set -euo pipefail
umask 077
cd -P "$(dirname "$(realpath "$0")")/.."
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export NUMBA_CACHE_DIR="$PWD/outputs/verification/numba"
python_bin="$PWD/.venv/bin/python"
kind=calibration
options=()
if [[ $# -eq 2 && $1 == --review-from ]]; then
    kind=review
    options=(--review-from "$2" --expect-jobs 13)
elif [[ $# -ne 0 ]]; then
    echo "Usage: $0 [--review-from PRIOR_RUN]" >&2
    exit 2
fi
"$PWD/scripts/cuda_preflight.sh"
run=$(mktemp -d "$PWD/outputs/batch1_5_${kind}_$(date +%Y%m%d_%H%M%S)_XXXX")
nohup setsid "$python_bin" -B -u -m scripts.run_fast_calibration --output-dir "$run" \
    --slots 2 --timeout-seconds 7200 --install "${options[@]}" > "$run/nohup.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$run/pid"
printf 'pid=%s\nrun=%s\n' "$pid" "$run"
# Allow for the CUDA startup backoff (5s + 15s) as well as planning.
for attempt in {1..60}; do
    if ! kill -0 "$pid" 2>/dev/null; then
        cat "$run/nohup.log" >&2
        exit 1
    fi
    if [[ -s "$run/summary.json" ]] && [[ $(grep -c ' started ' "$run/nohup.log") -ge 2 ]]; then
        exit 0
    fi
    sleep 1
done
echo "Startup still pending, check $run/nohup.log" >&2
exit 1
